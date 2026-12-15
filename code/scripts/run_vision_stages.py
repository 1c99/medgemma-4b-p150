"""Per-stage PCC of the TTNN vision tower + projector against the fp32 goldens (run inside the ttsim VM).

--mode chain    one device forward from pixels; every stage sees the device's own upstream output.
--mode teacher  each listed block gets the golden input of the previous stage, so a block's number
                is its own error, independent of drift upstream. Lets block ranges run in parallel.

Writes one JSON line per stage to --out as it goes (sim runs take hours).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.tt.profiles import PROFILES  # noqa: E402
from tt_medgemma.weights import active  # noqa: E402
from tt_medgemma.tt.runtime import check_tt_metal_pin, make_args, open_mesh  # noqa: E402


def parse_layers(s: str, n: int) -> list[int]:
    if s == "none":
        return []
    a, sep, b = s.partition(":")
    return list(range(int(a or 0), int(b) if b else n)) if sep else [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--sample", default="vqa_rad_test_0000")
    ap.add_argument("--mode", choices=["chain", "teacher"], required=True)
    ap.add_argument("--layers", default=":", help="teacher mode block range, e.g. 0:9; chain always runs all")
    ap.add_argument("--blocks", type=int, help="chain mode: stop after this many blocks, no head (negative controls)")
    ap.add_argument("--with-head", action="store_true", help="teacher mode: also post_layernorm and mm_projector")
    ap.add_argument("--perturb-weights", type=float, default=0.0, help="negative control: add N(0, s*std) to every vision weight")
    ap.add_argument("--save-features", type=Path, help="write the device mm_projector output [1,256,2560] (.pt) for the decoder")
    ap.add_argument("--ckpt", type=Path, help="chain mode: resumable checkpoint file (host copy of the latest block output)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    sha = check_tt_metal_pin()
    profile = PROFILES[a.profile]
    import torch
    import ttnn

    from tt_medgemma.tt.vision import VisionTower

    a.out.parent.mkdir(parents=True, exist_ok=True)
    log = a.out.open("a")

    def emit(rec):
        rec |= {"profile": profile.name, "sample": a.sample, "mode": a.mode, "tt_metal": sha[:8]}
        if a.perturb_weights:
            rec["negative_control"] = f"vision weights + N(0, {a.perturb_weights}*std)"
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    with open_mesh() as mesh:
        t = time.perf_counter()
        args = make_args(mesh, profile, cache_tag=f"perturbed{a.perturb_weights}" if a.perturb_weights else "")
        state_dict = args.load_state_dict()
        if a.perturb_weights:
            g = torch.Generator().manual_seed(0)
            for k, v in state_dict.items():
                if k.startswith("model.vision_tower") and v.is_floating_point() and v.numel() > 1:
                    state_dict[k] = v + torch.randn(v.shape, generator=g, dtype=torch.float32).to(v.dtype) * (a.perturb_weights * v.float().std())
        tower = VisionTower(mesh, args, state_dict, profile)
        emit({"event": "built", "model": active().key, "sim_wall_s": time.perf_counter() - t})

        def check(stage, dev, t0):
            got = tower.to_host(dev) if stage != "mm_projector" else ttnn.to_torch(dev).float()
            if stage == "mm_projector" and a.save_features:
                a.save_features.parent.mkdir(parents=True, exist_ok=True)
                torch.save(got, a.save_features)
            m = compare.metric(stage, got, compare.golden(a.sample, stage))
            emit(m.row() | {"sim_wall_s": time.perf_counter() - t0})
            return got

        if a.mode == "chain":
            pixels = compare.golden(a.sample, "input.pixel_values")
            ckpt = compare.ChainCheckpoint(a.ckpt)
            saved = ckpt.load()
            resume = None
            if saved is not None:
                resume = (saved["next_layer"], saved["x"])
                emit({"event": "resumed", "after_stage": saved["stage"]})
            t0 = [time.perf_counter()]

            def on_stage(stage, dev):
                got = check(stage, dev, t0[0])
                if stage == "vision.embeddings" or stage.startswith("vision.layer"):
                    ckpt.save(stage, 0 if stage == "vision.embeddings" else int(stage[-2:]) + 1, got)
                t0[0] = time.perf_counter()

            tower.forward(pixels, on_stage=on_stage, resume=resume, n_blocks=a.blocks)
            ckpt.clear()
        else:
            layers = parse_layers(a.layers, tower.n_layers)
            if 0 in layers:
                t0 = time.perf_counter()
                check("vision.embeddings", tower.embed(compare.golden(a.sample, "input.pixel_values")), t0)
            for i in layers:
                src = "vision.embeddings" if i == 0 else f"vision.layer{i - 1:02d}"
                x = tower.to_device(compare.golden(a.sample, src))
                t0 = time.perf_counter()
                check(f"vision.layer{i:02d}", tower.run_block(i, x), t0)
            if a.with_head:
                x = tower.to_device(compare.golden(a.sample, f"vision.layer{tower.n_layers - 1:02d}"))
                t0 = time.perf_counter()
                check("vision.post_layernorm", tower.post_layernorm(x), t0)
                x = tower.to_device(compare.golden(a.sample, "vision.post_layernorm"))
                t0 = time.perf_counter()
                check("mm_projector", tower.project(x), t0)
    emit({"event": "done"})


if __name__ == "__main__":
    main()
