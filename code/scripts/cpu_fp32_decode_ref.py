"""fp32 CPU decode reference for a golden sample that has no decode goldens (long_text). Host only.

HF fp32 (eager, CPU) prefills from the golden `decoder.inputs_embeds`, then decodes greedily through HF's KV cache.
Writes a .pt whose keys are golden stage names (`prefill.logits_last`, `decode.greedy_tokens`, `decode.stepNN.logits`),
the file run_decode_steps.py --ref scores the device against. Control: --check-sample medqa_test_0000_text reruns a
sample that has decode goldens and asserts every logits PCC is 1.000000 and every greedy token equal.
  python code/scripts/cpu_fp32_decode_ref.py --sample long_text --steps 4 --out <data>/decode_refs/long_text.fp32.pt
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402

from tt_medgemma.reference.model import load_reference  # noqa: E402
from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.weights import active  # noqa: E402


def decode_ref(model, sample: str, steps: int) -> dict:
    g = lambda s: compare.golden(sample, s)  # noqa: E731
    embeds = g("decoder.inputs_embeds").float()
    kw = {"attention_mask": torch.ones(embeds.shape[:2], dtype=torch.long)}
    if "input.token_type_ids" in compare.stages(sample):
        kw["token_type_ids"] = g("input.token_type_ids")
    with torch.inference_mode():
        out = model(inputs_embeds=embeds, use_cache=True, **kw)
        logits = out.logits[0, -1].float()
        ref = {"prefill.logits_last": logits.clone()}
        tokens = [int(logits.argmax())]
        past, mask = out.past_key_values, kw["attention_mask"]
        for k in range(1, steps + 1):
            tok = torch.tensor([[tokens[-1]]])
            mask = torch.cat([mask, torch.ones_like(tok)], dim=1)
            out = model(input_ids=tok, attention_mask=mask, past_key_values=past, use_cache=True)
            logits = out.logits[0, -1].float()
            ref[f"decode.step{k:02d}.logits"] = logits.clone()
            tokens.append(int(logits.argmax()))
            past = out.past_key_values
    ref["decode.greedy_tokens"] = torch.tensor(tokens)
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="long_text")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--check-sample", help="also rerun this sample, which has decode goldens, and require PCC 1")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    model = load_reference(active(), torch.float32)
    if a.check_sample:
        chk = decode_ref(model, a.check_sample, a.steps)
        gold = compare.golden(a.check_sample, "decode.greedy_tokens")[: a.steps + 1].tolist()
        assert chk["decode.greedy_tokens"].tolist() == gold, (chk["decode.greedy_tokens"].tolist(), gold)
        for k, v in chk.items():
            if k.endswith("logits") or k.endswith("logits_last"):
                p = compare.metric(k, v, compare.golden(a.check_sample, k)).pcc
                print(f"check {a.check_sample} {k} pcc {p:.6f}", flush=True)
                assert p > 0.999999, (k, p)
    ref = decode_ref(model, a.sample, a.steps)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ref, a.out)
    print(json.dumps({"sample": a.sample, "steps": a.steps, "dtype": "float32", "device": "cpu",
                      "input": "golden decoder.inputs_embeds", "out": str(a.out),
                      "greedy_tokens": ref["decode.greedy_tokens"].tolist()}), flush=True)


if __name__ == "__main__":
    main()
