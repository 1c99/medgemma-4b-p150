"""I8 on the device: resident decoder layers give the same logits as layers rebuilt per prefill, bit for bit.

One short text prompt through the device token embedding and a prefill over --layers (a chain prefix, so the check
fits the simulator): rebuilt layers once, then resident layers twice (the second call reuses the built blocks, as a
re-prefill per generated token does). Writes one JSON line to --out.

    python code/scripts/check_resident_layers.py --profile fast --layers 0:4 --out eval/sim/runs/i8_resident_fast.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tt_medgemma.tt.profiles import PROFILES  # noqa: E402
from tt_medgemma.tt.runtime import check_tt_metal_pin, make_args, open_mesh  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="fast")
    ap.add_argument("--layers", default="0:4")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sha = check_tt_metal_pin()
    import torch

    from tt_medgemma.host.preprocess import encode
    from tt_medgemma.reference.model import load_processor
    from tt_medgemma.tt.decoder import TextDecoder
    from tt_medgemma.weights import MEDGEMMA_4B_IT

    lo, hi = (int(x) for x in a.layers.split(":"))
    processor = load_processor(MEDGEMMA_4B_IT)
    ids = encode(processor, [{"role": "user", "content": [{"type": "text", "text": "Warm-up."}]}])["input_ids"]
    profile = PROFILES[a.profile]
    with open_mesh() as mesh:
        args = make_args(mesh, profile, max_seq_len=1024)
        sd = args.load_state_dict()
        runs, walls = {}, {}
        for name, resident, calls in (("rebuilt", False, 1), ("resident", True, 2)):
            dec = TextDecoder(mesh, args, sd, profile, resident=resident)
            emb = dec.embed(ids)
            for c in range(calls):
                t = time.perf_counter()
                runs[f"{name}{c}"] = dec.prefill(emb, layers=range(lo, hi))
                walls[f"{name}{c}"] = time.perf_counter() - t
            del dec
    ref = runs["rebuilt0"]
    rec = {"check": "resident_layers", "profile": profile.name, "layers": a.layers, "seq_len": int(ids.shape[1]),
           "tt_metal": sha[:8], "bit_identical": {k: bool(torch.equal(v, ref)) for k, v in runs.items()},
           "max_abs_vs_rebuilt": {k: float((v - ref).abs().max()) for k, v in runs.items()},
           "finite": bool(torch.isfinite(ref).all()), "sim_wall_s": walls}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    sys.exit(0 if all(rec["bit_identical"].values()) and rec["finite"] else 1)


if __name__ == "__main__":
    main()
