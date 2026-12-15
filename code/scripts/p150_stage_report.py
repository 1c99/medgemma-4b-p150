#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Score per-stage runs made on a p150 against the frozen gates (tt_medgemma/tt/gates.py) and list every stage next
to the ttsim value of the same run file name in eval/sim/runs.

    python code/scripts/p150_stage_report.py --runs packaging/evidence/p150/runs \
        --out packaging/evidence/p150/stage_report.json --md packaging/evidence/p150/stage_report.md

Verdict per run: "unfinished" (no `done` event: an interrupted run is no result), "pass" (every gated stage inside its gate, top-1 agrees where recorded), "FAIL", "ungated, top-1 mismatch"
(no stage of the run has a gate, but its top-1 differs from fp32; counted as a failure), "ungated" (no
stage of the run has a gate, nothing failed), "negative control fails its gates" (the expected result of a
negative control), "NEGATIVE CONTROL PASSED" (a broken control) or "negative control, no gate to fail" (its family
froze no gate; counted as a failure).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))

from tt_medgemma.tt import gates as G  # noqa: E402


def _last_by_key(rows: list[dict]) -> dict:
    return {(G.mode(r), G.key(r)): r for r in rows}


def _verdict(negctl: bool, gated: int, bad: list, top1: list, finished: bool) -> str:
    if not finished:
        return "unfinished"
    if negctl:
        if not gated:
            return "negative control, no gate to fail"
        return "negative control fails its gates" if bad else "NEGATIVE CONTROL PASSED"
    if bad or (top1 and gated):
        return "FAIL"
    if top1:
        return "ungated, top-1 mismatch"
    return "pass" if gated else "ungated"


def report(runs_dir: Path, sim_dir: Path) -> dict:
    gates = G.load()
    out = {"runs": {}, "stages": []}
    for path in sorted(Path(runs_dir).glob("*.jsonl")):
        records = G.read_records(path)
        rows = [r for r in records if "stage" in r and "profile" in r]
        if not rows:
            out["runs"][path.stem] = {"verdict": "no stage rows", "finished": False}
            continue
        negctl = any("negative_control" in r for r in rows)
        scored = [{k: v for k, v in r.items() if k != "negative_control"} for r in rows]
        bad = G.violations(scored, gates)
        top1 = [] if negctl else G.top1_violations(records)
        def gate_of(r):
            return gates["gates"].get(r["profile"], {}).get(G.mode(r), {}).get(G.key(r))
        gated = sum(gate_of(r) is not None for r in scored)
        finished = any(r.get("event") == "done" for r in records)
        out["runs"][path.stem] = {"verdict": _verdict(negctl, gated, bad, top1, finished), "gated": gated,
                                  "stages": len(rows), "violations": bad, "top1_violations": top1,
                                  "finished": finished, "negative_control": negctl}
        sim = sim_dir / path.name
        ref = _last_by_key(G.read_run(sim)) if sim.exists() else {}
        for (m, k), r in _last_by_key(scored).items():
            g, s = gate_of(r), ref.get((m, k))
            out["stages"].append({"run": path.stem, "profile": r["profile"], "mode": m, "sample": r["sample"],
                                  "stage": r["stage"], "rows": r.get("rows", "all"), "p150_pcc": r["pcc"],
                                  "ttsim_pcc": s["pcc"] if s else None, "p150_nrmse": r["nrmse"],
                                  "gate_pcc_min": g["pcc_min"] if g else None,
                                  "gate_nrmse_max": g["nrmse_max"] if g else None})
    return out


def _f(x, spec=".6f"):
    return "–" if x is None else format(x, spec)


def markdown(rep: dict) -> str:
    lines = ["| run | verdict | gated stages | stages | top-1 misses | finished |", "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['verdict']} | {v.get('gated', 0)} | {v.get('stages', 0)} | "
              f"{len(v.get('top1_violations') or [])} | {v['finished']} |"
              for k, v in rep["runs"].items()]
    lines += ["", "| run | stage | rows | p150 PCC | ttsim PCC | gate PCC min |", "|---|---|---|---|---|---|"]
    lines += [f"| {s['run']} | {s['stage']} | {s['rows']} | {_f(s['p150_pcc'])} | {_f(s['ttsim_pcc'])} | "
              f"{_f(s['gate_pcc_min'], '')} |" for s in rep["stages"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, default=REPO / "packaging" / "evidence" / "p150" / "runs")
    ap.add_argument("--sim", type=Path, default=REPO / "eval" / "sim" / "runs")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    rep = report(a.runs, a.sim)
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    if a.md:
        a.md.write_text(markdown(rep))
    print(markdown(rep))
    return 0 if all(v["verdict"] in ("pass", "ungated", "negative control fails its gates")
                    for v in rep["runs"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
