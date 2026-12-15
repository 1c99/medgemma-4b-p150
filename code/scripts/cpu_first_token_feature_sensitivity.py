"""How far can the image features move before fp32 changes its first token? Host only.

Takes a sample's golden prompt (`decoder.inputs_embeds`, image-block mask) and runs one HF fp32 prefill per variant of
the image rows: the golden fp32 features; the golden features plus iid Gaussian noise scaled to a target PCC (several
seeds per PCC); the bf16 CPU vision tower chained from the golden pixels
(--bf16-tower); the fp32 tower on given pixel_values files
(the VM server's encoding); and any device `mm_projector` files given.
Reports fp32's top-2 and the logit margin of the golden first token over the runner-up for each.
  python code/scripts/cpu_first_token_feature_sensitivity.py --sample cxr_describe --out eval/x.json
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


def noisy(feats: torch.Tensor, pcc: float, seed: int) -> torch.Tensor:
    """feats + N(0, s^2) with s chosen so that PCC(feats, out) is `pcc` in expectation."""
    g = torch.Generator().manual_seed(seed)
    std = float(feats.std())
    s = std * (1 / pcc**2 - 1) ** 0.5
    return feats + s * torch.randn(feats.shape, generator=g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="cxr_describe")
    ap.add_argument("--pcc", type=float, nargs="*", default=[0.995, 0.99, 0.98, 0.967])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--features", type=Path, nargs="*", default=[], help="device mm_projector .pt files")
    ap.add_argument("--pixels", type=Path, nargs="*", default=[],
                    help="pixel_values .pt files (e.g. the VM server's encoding) to run through the fp32 tower")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--bf16-tower", action="store_true", help="also the bf16 CPU tower (slow: one core on macOS)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    g = lambda s: compare.golden(a.sample, s)  # noqa: E731
    embeds = g("decoder.inputs_embeds").float()
    tt = g("input.token_type_ids")
    is_image = tt[0] == 1
    gold = g("mm_projector").float().reshape(-1, embeds.shape[-1])
    want = int(g("decode.greedy_tokens")[0])

    variants = [("golden", gold)]
    for p in [] if a.no_noise else a.pcc:
        variants += [(f"noise_pcc{p}_seed{k}", noisy(gold, p, k)) for k in range(a.seeds)]
    for f in a.features:
        variants.append((f"device:{f.name}", torch.load(f, weights_only=True).float().reshape(gold.shape)))
    model = load_reference(MEDGEMMA_4B_IT, torch.float32)
    for f in a.pixels:
        with torch.inference_mode():
            out = model.model.get_image_features(torch.load(f, weights_only=True).float())
        variants.append((f"fp32_tower:{f.name}", (out.pooler_output if hasattr(out, "pooler_output") else out).float().reshape(gold.shape)))
    if a.bf16_tower:
        with torch.inference_mode():
            out = model.to(torch.bfloat16).model.get_image_features(g("input.pixel_values").to(torch.bfloat16))
        variants.append(("cpu_bf16_tower", (out.pooler_output if hasattr(out, "pooler_output") else out).float().reshape(gold.shape)))
        model = load_reference(MEDGEMMA_4B_IT, torch.float32)
    mask = torch.ones(embeds.shape[:2], dtype=torch.long)
    rows = []
    for name, feats in variants:
        e = embeds.clone()
        e[0, is_image] = feats
        with torch.inference_mode():
            logits = model(inputs_embeds=e, attention_mask=mask, token_type_ids=tt).logits[0, -1].float()
        top = logits.topk(2)
        runner = int(top.indices[1]) if int(top.indices[0]) == want else int(top.indices[0])
        row = {"variant": name, "image_rows_pcc_vs_fp32": compare.metric("mm_projector", feats, gold).row()["pcc"],
               "top1": int(top.indices[0]), "top2": int(top.indices[1]), "top1_is_golden": int(top.indices[0]) == want,
               "golden_minus_best_other": float(logits[want] - logits[runner]), "best_other": runner}
        print(json.dumps(row), flush=True)
        rows.append(row)
    a.out.write_text(json.dumps({"sample": a.sample, "golden_first_token": want, "dtype": "float32",
                                 "input": "golden decoder.inputs_embeds, image rows replaced per variant",
                                 "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
