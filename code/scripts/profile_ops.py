"""Per-op inventory of the device graph; per-op device time on hardware.

  sim  (works now)  captures one SigLIP block (4096 tokens) and one decoder layer (--seq tokens) with
                    ttnn.graph in NO_DISPATCH mode and writes device-operation counts per forward (x27 blocks, x34 layers).
                    No kernel runs, so no times: ttsim wall time is not device time.
  hw   (p150 only)  run under tt-metal's profiler, then aggregate its ops CSV:
                      TT_METAL_DEVICE_PROFILER=1 python -m tracy -r -p code/scripts/profile_ops.py --mode hw-run
                      python code/scripts/profile_ops.py --mode hw-summary --csv generated/profiler/reports/<ts>/ops_perf_results_<ts>.csv
"""

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))


def device_ops(graph) -> tuple[list[str], list[str]]:
    """Device operations (one program launch each), the unit tt-metal's profiler CSV has one row per, and the
    other calltrace names. Device op structs end in "Operation": most in "DeviceOperation", SDPA in "SDPAOperation"."""
    import ttnn

    trace = [str(op) for op in ttnn.graph.extract_calltrace(graph)]
    ops = [op for op in trace if op.endswith("Operation")]
    assert ops, "graph capture recorded no device operations"
    return ops, sorted(set(trace) - set(ops))


def build(profile_name: str, seq: int):
    import torch

    from tt_medgemma.tt.decoder import TextDecoder, padded_len
    from tt_medgemma.tt.profiles import PROFILES
    from tt_medgemma.tt.runtime import make_args
    from tt_medgemma.tt.vision import VisionTower

    def run(mesh, capture):
        profile = PROFILES[profile_name]
        args = make_args(mesh, profile)
        sd = args.load_state_dict()
        tower, dec = VisionTower(mesh, args, sd, profile), TextDecoder(mesh, args, sd, profile)
        layer = dec.layer(0)
        xv = tower.to_device(torch.zeros(1, 4096, args.vision_dim))
        xd = dec.to_device(torch.zeros(1, seq, args.dim))
        rot = dec.rot_mats(padded_len(seq))
        return {"vision_block": capture(lambda: tower.run_block(0, xv)), "decoder_layer": capture(lambda: dec.run_layer(layer, xd, rot))}

    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sim", "hw-run", "hw-summary"], default="sim")
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--seq", type=int, default=384)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "sim" / "profile_ops_sim.json")
    a = ap.parse_args()

    if a.mode == "hw-summary":
        rows = list(csv.DictReader(a.csv.open()))
        agg = collections.defaultdict(lambda: [0, 0.0])
        for r in rows:
            agg[r["OP CODE"]][0] += 1
            agg[r["OP CODE"]][1] += float(r.get("DEVICE KERNEL DURATION [ns]") or 0) / 1e3
        out = {op: {"count": n, "device_us": us} for op, (n, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])}
        print(json.dumps(out, indent=1))
        return

    import ttnn

    from tt_medgemma.tt.runtime import open_mesh

    def capture(fn):
        if a.mode == "hw-run":
            fn()
            ttnn.synchronize_device(mesh)
            return None
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
        fn()
        ops, others = device_ops(ttnn.graph.end_graph_capture())
        return collections.Counter(ops), others

    with open_mesh() as mesh:
        counts = build(a.profile, a.seq)(mesh, capture)
    if a.mode == "sim":
        for unit, (ops, _) in counts.items():
            assert any("SDPA" in op for op in ops) and any("Matmul" in op for op in ops), f"{unit}: attention or matmul missing"
        per_forward = {"vision_block": 27, "decoder_layer": 34}
        out = {k: {"ops_per_unit": dict(v.most_common()), "units_per_forward": per_forward[k],
                   "ops_per_forward": sum(v.values()) * per_forward[k], "other_calltrace_names": others}
               for k, (v, others) in counts.items()}
        out |= {"profile": a.profile, "decoder_seq": a.seq, "note": "op counts only; NO_DISPATCH capture, no timing"}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
