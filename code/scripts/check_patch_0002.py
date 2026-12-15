"""Device check for patches/0002: the patched upstream TtLayerNorm with gemma3's fp32 config reproduces this
port's measured vision LayerNorm bit for bit, and unpatched upstream does not reach it (run inside the ttsim VM).
The verdict row from packaging/upstream/gemma3-vision-layernorm/gate.py is written last; exit 1 when it fails.

Input: golden vision.embeddings (4096 tokens) through block 0's first LayerNorm; reference is fp32 torch.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tt_medgemma.tt.overlay import install  # noqa: E402

install()

import torch  # noqa: E402

from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.tt.profiles import PROFILES  # noqa: E402
from tt_medgemma.tt.runtime import make_args, open_mesh  # noqa: E402
from tt_medgemma.tt.vision import PREFIX, LayerNorm, VisionTower  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="vqa_rad_test_0000")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import ttnn
    from models.tt_transformers.tt.multimodal.llama_layernorm import TtLayerNorm

    profile = PROFILES["accurate"]
    x = compare.golden(a.sample, "vision.embeddings")
    with open_mesh() as mesh:
        args = make_args(mesh, profile)
        sd = args.load_state_dict()
        w, b = (sd[f"{PREFIX}encoder.layers.0.ln_1.{n}"].float() for n in ("weight", "bias"))
        ref = torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, args.norm_eps)
        tower = VisionTower(mesh, args, sd, profile)
        dev = tower.to_device(x)

        def ln(kernel):
            return TtLayerNorm(device=mesh, dim=args.vision_dim, state_dict=sd, state_dict_prefix=f"{PREFIX}encoder.layers.0.ln_1.",
                               weight_dtype=ttnn.bfloat16, eps=args.norm_eps, compute_kernel_config=kernel)

        port = tower.to_host(tower.block(0).ln_1(dev))
        patched = tower.to_host(ln(args.compute_kernel_config_layernorm_fp32)(dev))
        unpatched = tower.to_host(ln(None)(dev))
        assert isinstance(tower.block(0).ln_1, LayerNorm)
    rows = [compare.metric("ln1_" + n, t, ref).row() | {"bitwise_equal_to_port": bool(torch.equal(t, port))}
            for n, t in (("port", port), ("patched_upstream", patched), ("unpatched_upstream", unpatched))]
    v = load_gate().verdict({r["stage"]: r for r in rows})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r | {"sample": a.sample}) + "\n" for r in [*rows, v]))
    print(a.out.read_text())
    if not v["pass"]:
        sys.exit(1)


def load_gate():
    path = ROOT / "packaging" / "upstream" / "gemma3-vision-layernorm" / "gate.py"
    spec = importlib.util.spec_from_file_location("ln_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    main()
