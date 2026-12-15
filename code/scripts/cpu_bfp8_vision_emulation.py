"""The `fast` vision tower's weight rounding, emulated on CPU: how much of the device chain's drift does it explain?
Host only.

Rounds every nn.Linear weight of the SigLIP encoder to bfloat8_b (blocks of 16 values along the output dimension,
as the transposed [in, out] tile rows hold them; one shared exponent, sign plus 7 mantissa bits, round to nearest),
keeps everything else and every activation fp32, runs the tower from the golden pixels and scores post_layernorm and
mm_projector against the goldens. --save writes the projector output for cpu_first_token_feature_sensitivity.py.
  python code/scripts/cpu_bfp8_vision_emulation.py --sample vqa_rad_test_0000 --out eval/x.json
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


def bfp8(w: torch.Tensor) -> torch.Tensor:
    """[out, in] weight -> the same values rounded to bfloat8_b blocks of 16 along `out`."""
    t = w.float().T.contiguous()
    k, n = t.shape
    assert n % 16 == 0, n
    b = t.reshape(k, n // 16, 16)
    amax = b.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    scale = torch.exp2(torch.floor(torch.log2(amax)) - 6)
    q = (b / scale).round().clamp(-127, 127) * scale
    return q.reshape(k, n).T.contiguous().to(w.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="vqa_rad_test_0000")
    ap.add_argument("--save", type=Path, help="write the emulated mm_projector output (.pt)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    model = load_reference(MEDGEMMA_4B_IT, torch.float32)
    vt = model.model.vision_tower
    n = 0
    with torch.no_grad():
        for m in vt.encoder.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.copy_(bfp8(m.weight))
                n += 1
    outs = {}
    vt.post_layernorm.register_forward_hook(lambda m, i, o: outs.__setitem__("vision.post_layernorm", o))
    with torch.inference_mode():
        f = model.model.get_image_features(compare.golden(a.sample, "input.pixel_values").float())
    outs["mm_projector"] = f.pooler_output if hasattr(f, "pooler_output") else f
    rows = [compare.metric(s, outs[s], compare.golden(a.sample, s)).row() for s in outs]
    for r in rows:
        print(json.dumps(r), flush=True)
    if a.save:
        torch.save(outs["mm_projector"].float().clone(), a.save)
    a.out.write_text(json.dumps({"sample": a.sample, "emulation": f"bfloat8_b weights on {n} encoder nn.Linear, fp32 elsewhere",
                                 "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
