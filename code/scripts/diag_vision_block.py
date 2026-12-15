"""Sub-op PCC of one SigLIP block on device vs fp32 torch on the same input (run inside the ttsim VM).

Each sub-op gets the fp32 reference input (teacher forcing), so every row is that op's own error.
Input: the first --tokens rows of the golden input to block --layer (attention runs over those rows only,
in both the reference and on device). Real MedGemma weights, read straight from the safetensors.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.tt.profiles import PROFILES  # noqa: E402
from tt_medgemma.tt.runtime import WEIGHTS, make_args, open_mesh  # noqa: E402

HEADS, EPS = 16, 1e-6


def hf_layer(i: int) -> dict:
    prefix = f"vision_tower.vision_model.encoder.layers.{i}."
    idx = json.loads((WEIGHTS / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for k, f in idx.items():
        if k.startswith(prefix):
            with safe_open(WEIGHTS / f, "pt") as h:
                out[k[len(prefix):]] = h.get_tensor(k).float()
    return out


def reference(w, x):
    ln = lambda t, n: torch.nn.functional.layer_norm(t, (t.shape[-1],), w[f"{n}.weight"], w[f"{n}.bias"], EPS)
    lin = lambda t, n: t @ w[f"{n}.weight"].T + w[f"{n}.bias"]
    r = {"ln1": ln(x, "layer_norm1")}
    b, s, d = x.shape
    q, k, v = (lin(r["ln1"], f"self_attn.{n}_proj").view(b, s, HEADS, -1).transpose(1, 2) for n in "qkv")
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, d)
    r["attn"] = lin(o, "self_attn.out_proj")
    r["res1"] = x + r["attn"]
    r["ln2"] = ln(r["res1"], "layer_norm2")
    r["fc1"] = lin(r["ln2"], "mlp.fc1")
    r["gelu"] = torch.nn.functional.gelu(r["fc1"], approximate="tanh")
    r["mlp"] = lin(r["gelu"], "mlp.fc2")
    r["out"] = r["res1"] + r["mlp"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="accurate")
    ap.add_argument("--sample", default="vqa_rad_test_0000")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    profile = PROFILES[a.profile]
    import ttnn

    from tt_medgemma.tt.vision import VisionTower

    src = "vision.embeddings" if a.layer == 0 else f"vision.layer{a.layer - 1:02d}"
    x = compare.golden(a.sample, src)[:, : a.tokens]
    ref = reference(hf_layer(a.layer), x)
    rows = []
    with open_mesh() as mesh:
        args = make_args(mesh, profile)
        tower = VisionTower(mesh, args, args.load_state_dict(), profile)
        blk = tower.block(a.layer)
        dev = tower.to_device
        host = tower.to_host

        def run(name, fn, inp):
            got = host(fn(dev(inp)))
            m = compare.metric(name, got, ref[name])
            rows.append(m.row() | {"profile": profile.name, "layer": a.layer, "tokens": a.tokens})
            print(json.dumps(rows[-1]), flush=True)

        run("ln1", blk.ln_1, x)
        run("attn", lambda t: blk.attn(t), ref["ln1"])
        run("ln2", blk.ln_2, ref["res1"])
        run("mlp", blk.mlp, ref["ln2"])
        run("gelu", lambda t: ttnn.gelu(t), ref["fc1"])
        run("out", lambda t: blk(t), x)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
