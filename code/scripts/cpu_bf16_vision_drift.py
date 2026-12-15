"""How far does a bf16 SigLIP tower drift from the fp32 goldens on CPU, chained from pixels? Host only.

The chained device vision tower loses PCC block by block. This runs the same chain in HF on CPU with bf16
weights and activations (eager attention) and scores every golden stage, so the device chain can be read
against what bf16 alone costs.
  python code/scripts/cpu_bf16_vision_drift.py [--sample vqa_rad_test_0000]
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
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "cpu_bf16_vision_drift.json")
    a = ap.parse_args()
    model = load_reference(MEDGEMMA_4B_IT, torch.bfloat16)
    vt = model.model.vision_tower
    outs = {}
    hooks = [vt.embeddings.register_forward_hook(lambda m, i, o: outs.__setitem__("vision.embeddings", o))]
    hooks += [l.register_forward_hook(lambda m, i, o, n=f"vision.layer{k:02d}": outs.__setitem__(n, o[0] if isinstance(o, tuple) else o))
              for k, l in enumerate(vt.encoder.layers)]
    hooks.append(vt.post_layernorm.register_forward_hook(lambda m, i, o: outs.__setitem__("vision.post_layernorm", o)))
    with torch.inference_mode():
        feats = model.model.get_image_features(compare.golden(a.sample, "input.pixel_values").to(torch.bfloat16))
    outs["mm_projector"] = feats.pooler_output if hasattr(feats, "pooler_output") else feats
    rows = [compare.metric(s, outs[s], compare.golden(a.sample, s)).row() for s in outs]
    for r in rows:
        print(f"{r['stage']:<22} pcc {r['pcc']:.6f} nrmse {r['nrmse']:.4f}")
    a.out.write_text(json.dumps({"sample": a.sample, "backend": "cpu_bf16 eager, chained from pixels", "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
