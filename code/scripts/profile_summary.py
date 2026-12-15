"""Op tables (markdown) from a tt-metal profiler ops CSV, or from the op-count JSON of profile_ops.py --mode sim.

    python code/scripts/profile_summary.py --counts <profile_ops sim JSON>        # counts per unit and per forward
    python code/scripts/profile_summary.py --csv ops_perf_results_<ts>.csv [--top 15]   # device time per op code (p150)

The sim JSON has op counts only: NO_DISPATCH capture, no kernel runs, no times. Device times come from a profiler
CSV of a real p150 run (profile_ops.py --mode hw-run).
"""

import argparse
import collections
import csv
import json
from pathlib import Path


def counts_tables(path: Path) -> str:
    d = json.loads(path.read_text())
    out = [f"Device-operation counts, profile `{d.get('profile')}`, decoder sequence {d.get('decoder_seq')} "
           f"({d.get('note', '')}).", "", "| unit | units per forward | ops per unit | ops per forward |", "|---|---|---|---|"]
    units = {k: v for k, v in d.items() if isinstance(v, dict) and "ops_per_unit" in v}
    for unit, v in units.items():
        out.append(f"| {unit} | {v['units_per_forward']} | {sum(v['ops_per_unit'].values())} | {v['ops_per_forward']} |")
    for unit, v in units.items():
        out += ["", f"`{unit}`, per unit:", "", "| op | count |", "|---|---|"]
        out += [f"| {op} | {n} |" for op, n in sorted(v["ops_per_unit"].items(), key=lambda x: -x[1])]
    return "\n".join(out)


def csv_tables(path: Path, top: int) -> str:
    rows = list(csv.DictReader(path.open()))
    col = next(c for c in rows[0] if c.startswith("DEVICE KERNEL DURATION"))
    per_op, n = collections.defaultdict(float), collections.Counter()
    for r in rows:
        if r.get(col):
            per_op[r["OP CODE"]] += float(r[col]) / 1e3
            n[r["OP CODE"]] += 1
    total = sum(per_op.values())
    out = [f"Device kernel time from `{path.name}`: {total:.1f} us over {sum(n.values())} ops.", "",
           "| op code | calls | device us | share |", "|---|---|---|---|"]
    for op, us in sorted(per_op.items(), key=lambda x: -x[1])[:top]:
        out.append(f"| {op} | {n[op]} | {us:.1f} | {us / total:.1%} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--counts", type=Path)
    src.add_argument("--csv", type=Path)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    text = counts_tables(a.counts) if a.counts else csv_tables(a.csv, a.top)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
