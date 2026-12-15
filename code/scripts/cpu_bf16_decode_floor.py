"""What do bf16 weights alone cost the KV-decode logits? HF on CPU, scored like run_decode_steps.py. Host only.

Same inputs as the device decode runs: prefill from the golden `decoder.inputs_embeds` (image-block mask through
token_type_ids), then teacher-forced decode steps fed the fp32 greedy tokens through HF's KV cache. Each step's
last-token logits are scored against the fp32 goldens (PCC, NRMSE, top-1), and the prefill's per-layer hidden
states against the golden decoder.layerNN, for reading the device's chained decoder table against bf16 alone.
`--dtype float32` must reproduce the goldens (PCC 1, every top-1 equal): that is the check that this harness feeds the
model what the goldens saw.
  python code/scripts/cpu_bf16_decode_floor.py --sample cxr_describe [--dtype float32]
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
from tt_medgemma.weights import active, per_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="cxr_describe")
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    a.out = a.out or per_model(ROOT / "eval" / f"cpu_{a.dtype}_decode_floor_{a.sample}.json")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, a.dtype)
    model = load_reference(active(), dtype)
    g = lambda s: compare.golden(a.sample, s)  # noqa: E731
    stages = compare.stages(a.sample)
    embeds = g("decoder.inputs_embeds").to(dtype)
    kw = {"attention_mask": torch.ones(embeds.shape[:2], dtype=torch.long)}
    if "input.token_type_ids" in stages:
        kw["token_type_ids"] = g("input.token_type_ids")
    greedy = g("decode.greedy_tokens").tolist()
    rows = []

    def score(stage, logits, step):
        ref = g(stage).float().flatten()
        got = logits.float().flatten()
        rows.append({**compare.metric(stage, got, ref).row(), "step": step, "top1": int(got.argmax()),
                     "top1_ref": int(ref.argmax()), "top1_agree": int(got.argmax()) == int(ref.argmax())})

    lm = model.model.language_model
    hidden = {}
    hooks = [l.register_forward_hook(lambda m, i, o, n=f"decoder.layer{k:02d}": hidden.setdefault(n, o[0] if isinstance(o, tuple) else o))
             for k, l in enumerate(lm.layers)]
    hooks.append(lm.norm.register_forward_hook(lambda m, i, o: hidden.setdefault("decoder.final_norm", o)))
    with torch.inference_mode():
        out = model(inputs_embeds=embeds, use_cache=True, **kw)
        for h in hooks:
            h.remove()
        for n, t in hidden.items():
            if n in stages:
                rows.append({**compare.metric(n, t, g(n)).row(), "step": 0})
        score("prefill.logits_last", out.logits[0, -1], 0)
        past, mask = out.past_key_values, kw["attention_mask"]
        for k in range(1, a.steps + 1):
            tok = torch.tensor([[greedy[k - 1]]])
            mask = torch.cat([mask, torch.ones_like(tok)], dim=1)
            out = model(input_ids=tok, attention_mask=mask, past_key_values=past, use_cache=True)
            score(f"decode.step{k:02d}.logits", out.logits[0, -1], k)
            past = out.past_key_values
    for r in rows:
        print(f"{r['stage']:<22} pcc {r['pcc']:.6f} nrmse {r['nrmse']:.4f} top1 {r.get('top1', '')} ({r.get('top1_ref', '')})")
    a.out.write_text(json.dumps({"sample": a.sample, "dtype": a.dtype, "device": "cpu", "attn": "eager",
                                 "input": "golden decoder.inputs_embeds", "rows": rows}, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
