"""Compare two eval result files (e.g. bf16 vs the fp32 golden): per-item agreement, and metric deltas when the
candidate covers the reference's full item list (a --limit run is a prefix of it and gets agreement only)."""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    ref, cand = json.loads(args.reference.read_text()), json.loads(args.candidate.read_text())
    report = {"reference": str(args.reference), "candidate": str(args.candidate), "model": ref["model"], "splits": {}}
    for split, tasks in cand["splits"].items():
        for task, c in tasks.items():
            r = ref["splits"][split][task]
            ref_items = {x["row"]: x for x in r["items"]}
            assert all(x["row"] in ref_items for x in c["items"]), f"{split}/{task}: candidate has rows the reference lacks"
            pairs = [(ref_items[x["row"]], x) for x in c["items"]]
            same = sum(a["pred"] == b["pred"] for a, b in pairs)
            entry = {"n": len(pairs), "prediction_agreement": same / len(pairs), "candidate_metrics": c["metrics"],
                     "per_item": [{"row": b["row"], "gold": b["gold"], "reference": a["pred"], "candidate": b["pred"]} for a, b in pairs]}
            if len(pairs) == len(r["items"]):
                entry |= {"reference_metrics": r["metrics"], "delta": {k: (c["metrics"][k] - r["metrics"][k]) for k, v in r["metrics"].items()
                                                                      if isinstance(v, float) and isinstance(c["metrics"].get(k), float)}}
            report["splits"].setdefault(split, {})[task] = entry
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
