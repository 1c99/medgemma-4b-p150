"""Does patch 0001 move device last-token logits toward HF's bidirectional-image reference? Host only.

Scores each saved device logits vector (image-mask and causal device prefills, run_decoder_stages.py --save-logits)
against both fp32 HF references: `prefill.logits_last` (HF's image-block mask) and
`ablation.causal_image_mask.logits_last` (HF with token_type_ids dropped, i.e. what unpatched TT computes).
  python code/scripts/mask_fix_logits.py [--profile accurate] [--sample vqa_rad_test_0000]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402

from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.tt.runtime import DATA  # noqa: E402

DEVICE_OUT = DATA / "device_out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--sample", default="vqa_rad_test_0000")
    ap.add_argument("--out", type=Path, help="default eval/sim/mask_fix_logits_<profile>.json")
    a = ap.parse_args()
    a.out = a.out or ROOT / "eval" / "sim" / f"mask_fix_logits_{a.profile}.json"
    refs = {"hf_image_mask": compare.golden(a.sample, "prefill.logits_last").flatten(),
            "hf_causal": compare.golden(a.sample, "ablation.causal_image_mask.logits_last").flatten()}
    rows = [{"device": "-", "reference": "hf_image_mask vs hf_causal",
             **compare.metric("logits", refs["hf_causal"], refs["hf_image_mask"]).row()}]
    for mask in ("image", "causal"):
        path = DEVICE_OUT / f"{a.sample}.logits.{a.profile}.{mask}.pt"
        if not path.exists():
            continue
        dev = torch.load(path, weights_only=True).float().flatten()
        for name, ref in refs.items():
            m = compare.metric("logits", dev, ref).row()
            rows.append({"device": f"{a.profile} {mask}", "reference": name, **m, "top1_device": int(dev.argmax()),
                         "top1_ref": int(ref.argmax()), "top5_overlap": len(set(dev.topk(5).indices.tolist()) & set(ref.topk(5).indices.tolist()))})
    for r in rows:
        print(f"{r['device']:>16} vs {r['reference']:<28} pcc {r['pcc']:.6f} nrmse {r['nrmse']:.4f} max_abs {r['max_abs']:.3f}")
    a.out.write_text(json.dumps({"sample": a.sample, "profile": a.profile, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
