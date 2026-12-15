"""Greedy fp32 CPU decode on the device vision tower's image features: does the vision drift alone move the answer?
Host only.

`--teacher` feeds a given token sequence (a device run's output) and reports fp32's own top-1 at every position, which
separates "the device decoded the same history differently" from "the device started from a different first token".

Takes the golden prompt (`decoder.inputs_embeds`, image-block mask), puts the saved device `mm_projector` output in
the image rows, and decodes greedily in HF fp32 through its KV cache. With the golden features instead
(`--features golden`) it must reproduce `decode.greedy_tokens`, the check that the harness matches the goldens.
  python code/scripts/cpu_greedy_device_features.py --sample vqa_rad_test_0000 --features <path.pt> --steps 15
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
from tt_medgemma.weights import MEDGEMMA_4B_IT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="vqa_rad_test_0000")
    ap.add_argument("--features", required=True, help="device mm_projector .pt, or 'golden'")
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--teacher", type=int, nargs="*", default=[],
                    help="feed these token ids instead of the argmax (e.g. a device run's tokens) and report fp32's top-1 at each")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    g = lambda s: compare.golden(a.sample, s)  # noqa: E731
    embeds = g("decoder.inputs_embeds").float().clone()
    tt = g("input.token_type_ids")
    is_image = tt[0] == 1
    if a.features != "golden":
        feats = torch.load(a.features, weights_only=True).float().reshape(-1, embeds.shape[-1])
        embeds[0, is_image] = feats
        image_pcc = compare.metric("mm_projector", feats, g("mm_projector")).row()["pcc"]
    else:
        image_pcc = 1.0
    model = load_reference(MEDGEMMA_4B_IT, torch.float32)
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos])
    mask = torch.ones(embeds.shape[:2], dtype=torch.long)
    steps = []
    with torch.inference_mode():
        out = model(inputs_embeds=embeds, attention_mask=mask, token_type_ids=tt, use_cache=True)
        for _ in range(a.steps + 1):
            logits = out.logits[0, -1].float()
            top = logits.topk(2)
            tok = int(top.indices[0])
            steps.append({"token": tok, "runner_up": int(top.indices[1]), "margin": float(top.values[0] - top.values[1])})
            k = len(steps) - 1
            if k < len(a.teacher):
                steps[-1]["fed"] = tok = a.teacher[k]
                steps[-1]["fed_logit_gap"] = float(top.values[0] - logits[tok])
            if tok in stop or (a.teacher and k + 1 >= len(a.teacher)):
                break
            t = torch.tensor([[tok]])
            mask = torch.cat([mask, torch.ones_like(t)], dim=1)
            out = model(input_ids=t, attention_mask=mask, past_key_values=out.past_key_values, use_cache=True)
    res = {"sample": a.sample, "features": a.features, "image_rows_pcc_vs_fp32": image_pcc, "dtype": "float32",
           "token_ids": [s["token"] for s in steps], "steps": steps,
           "golden_greedy": g("decode.greedy_tokens").tolist()}
    print(json.dumps({k: res[k] for k in ("features", "image_rows_pcc_vs_fp32", "token_ids", "golden_greedy")}))
    for s in steps:
        print(s)
    a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
