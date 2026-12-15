"""Collect the image-path queue's outputs into tables: device task accuracy next to fp32 on the same items, answer
agreement with fp32, per-item tokens, server requests against the fp32 reference tokens, and teacher-forced decode
top-1 agreement. Every expected output is read from the job list, so a job that has not finished shows as missing.

  python code/scripts/image_path_harvest.py --jobs jobs/image_path.jobs --fp32 eval/results_fp32_cpu.json \
      --out eval/sim/image_path/harvest.json --md eval/sim/image_path/harvest.md
"""

import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tt_medgemma.host import postprocess as post  # noqa: E402

CONSTANT_ANSWER = {"vqa_rad": "yes", "medqa": "A"}


def answer(task: str, pred: str):
    return post.closed_prediction(pred) if task == "vqa_rad" else pred


def correct(task: str, pred: str, gold: str) -> bool:
    a = answer(task, pred)
    return a is not None and a == (post.normalize_answer(gold) if task == "vqa_rad" else gold)


def flag(words, name, default=None):
    return words[words.index(name) + 1] if name in words else default


def parse_jobs(path: Path):
    """[(id, kind, words)] for the eval, server and decode jobs of a job list."""
    out = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        jid, _lock, cmd = line.split(None, 2)
        words = shlex.split(cmd.replace(";", " ; "))
        kind = ("eval" if "code/scripts/eval.py" in words else "server" if "packaging/sim_server_smoke.sh" in words
                else "decode" if "code/scripts/run_decode_steps.py" in words else None)
        if kind:
            out.append((jid, kind, words))
    return out


def eval_tables(jobs, fp32: dict, root: Path) -> dict:
    groups = {}
    for jid, kind, w in jobs:
        if kind != "eval":
            continue
        profile, task, split = flag(w, "--tt-profile", "fast"), flag(w, "--tasks"), flag(w, "--split", "gate")
        for row in flag(w, "--rows").split(","):
            groups.setdefault(f"{profile}/{task}", {"profile": profile, "task": task, "split": split, "jobs": []})[
                "jobs"].append((jid, int(row), root / flag(w, "--out")))
    tables = {}
    for key, g in groups.items():
        task = g["task"]
        ref = {x["row"]: x for x in fp32["splits"][g["split"]][task]["items"]}
        items = []
        for jid, row, out in g["jobs"]:
            r = ref[row]
            item = {"row": row, "job": jid, "gold": r["gold"], "fp32_pred": r["pred"],
                    "fp32_answer": answer(task, r["pred"]), "fp32_correct": correct(task, r["pred"], r["gold"])}
            if out.exists():
                tt = next(x for x in json.loads(out.read_text())["splits"][g["split"]][task]["items"] if x["row"] == row)
                item |= {"status": "done", "tt_pred": tt["pred"], "tt_answer": answer(task, tt["pred"]),
                         "tt_correct": correct(task, tt["pred"], r["gold"]), "tt_token_ids": tt.get("token_ids"),
                         "sim_wall_s": tt.get("s")}
                item["agree"] = item["tt_answer"] is not None and item["tt_answer"] == item["fp32_answer"]
            else:
                item["status"] = "missing"
            items.append(item)
        done = [x for x in items if x["status"] == "done"]
        mean = (lambda xs: sum(xs) / len(xs) if xs else None)
        tables[key] = {
            "profile": g["profile"], "task": task, "split": g["split"], "rows": [x["row"] for x in items],
            "n_expected": len(items), "n_done": len(done), "complete": len(done) == len(items),
            "agreement": mean([float(x["agree"]) for x in done]),
            "n_unparseable_fp32": sum(x["fp32_answer"] is None for x in done),
            "n_unparseable_tt": sum(x["tt_answer"] is None for x in done),
            "unparseable_rows": [x["row"] for x in done if x["fp32_answer"] is None or x["tt_answer"] is None],
            "tt_accuracy": mean([float(x["tt_correct"]) for x in done]),
            "fp32_accuracy": mean([float(x["fp32_correct"]) for x in done]),
            "fp32_accuracy_all_rows": mean([float(x["fp32_correct"]) for x in items]),
            "constant_control_answer": CONSTANT_ANSWER[task],
            "constant_control_agreement": mean([float(x["fp32_answer"] == CONSTANT_ANSWER[task]) for x in done]),
            "items": items}
    return tables


def server_rows(jobs, root: Path) -> list:
    rows = []
    for jid, kind, w in jobs:
        if kind != "server":
            continue
        i = w.index("packaging/sim_server_smoke.sh")
        profile, sample, n, stem = w[i + 1: i + 5]
        p = root / f"{stem}.smoke.json"
        row = {"id": jid, "profile": profile, "sample": sample, "max_new_tokens": int(n), "file": str(p)}
        if not p.exists():
            rows.append(row | {"status": "missing"})
            continue
        e = json.loads(p.read_text())
        pred, m = e.get("predict") or {}, e.get("reference_metrics") or {}
        rows.append(row | {"status": "done", "result": e.get("result"), "text": pred.get("text"),
                           "tt_token_ids": pred.get("token_ids"), "fp32_token_ids": e.get("reference_token_ids"),
                           "first_token_match": m.get("first_token_match"), "prefix_tokens": m.get("prefix_tokens"),
                           "all_tokens_match": m.get("all_tokens_match"),
                           "generate_sim_s": (pred.get("timing_ms") or {}).get("generate", 0) / 1e3})
    return rows


def decode_rows(jobs, root: Path) -> list:
    rows = []
    for jid, kind, w in jobs:
        if kind != "decode":
            continue
        p = root / flag(w, "--out")
        row = {"id": jid, "profile": flag(w, "--profile"), "sample": flag(w, "--sample"), "file": str(p)}
        if not p.exists():
            rows.append(row | {"status": "missing"})
            continue
        recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        ev = [r for r in recs if r.get("event") == "logits"]
        pcc = {r["stage"]: r["pcc"] for r in recs if "stage" in r and "pcc" in r}
        rows.append(row | {"status": "done", "finished": any(r.get("event") == "done" for r in recs),
                           "top1_agree": f"{sum(r['top1_agree'] for r in ev)}/{len(ev)}",
                           "steps": [{"step": r.get("step"), "stage": r["for_stage"], "top1_tt": r["top1_tt"],
                                      "top1_fp32": r["top1_ref"], "agree": r["top1_agree"],
                                      "top5_overlap": r.get("top5_overlap"), "pcc": pcc.get(r["for_stage"])}
                                     for r in ev]})
    return rows


def fmt(x, spec=".3f"):
    return "" if x is None else format(x, spec)


def markdown(h: dict) -> str:
    out = ["| profile | task | items | agreement with fp32 | tt accuracy | fp32 accuracy (same items) | constant-answer control | unparseable fp32/tt (never agree) |",
           "|---|---|---|---|---|---|---|---|"]
    for t in h["eval"].values():
        out.append(f"| {t['profile']} | {t['task']} | {t['n_done']}/{t['n_expected']} | {fmt(t['agreement'])} | "
                   f"{fmt(t['tt_accuracy'])} | {fmt(t['fp32_accuracy'])} | {fmt(t['constant_control_agreement'])} | "
                   f"{t['n_unparseable_fp32']}/{t['n_unparseable_tt']} |")
    out += ["", "| profile | task | row | gold | fp32 | tt | agree | tt token ids | sim wall s |", "|---|---|---|---|---|---|---|---|---|"]
    for t in h["eval"].values():
        for x in t["items"]:
            out.append(f"| {t['profile']} | {t['task']} | {x['row']} | {x['gold']!r} | {x['fp32_pred']!r} | "
                       f"{x.get('tt_pred', 'missing')!r} | {x.get('agree', '')} | {x.get('tt_token_ids') or ''} | "
                       f"{fmt(x.get('sim_wall_s'), '.0f')} |")
    out += ["", "| server job | profile | sample | status | text | tt token ids | fp32 token ids | first token | prefix | generate sim s |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for s in h["server"]:
        out.append(f"| {s['id']} | {s['profile']} | {s['sample']} | {s['status']} | {s.get('text', '')!r} | "
                   f"{s.get('tt_token_ids') or ''} | {s.get('fp32_token_ids') or ''} | {s.get('first_token_match', '')} | "
                   f"{s.get('prefix_tokens', '')} | {fmt(s.get('generate_sim_s'), '.0f')} |")
    out += ["", "| decode job | profile | sample | status | top-1 agree | per step tt (fp32) |", "|---|---|---|---|---|---|"]
    for d in h["decode"]:
        steps = " ".join(f"{s['top1_tt']}({s['top1_fp32']})" for s in d.get("steps", []))
        out.append(f"| {d['id']} | {d['profile']} | {d['sample']} | {d['status']} | {d.get('top1_agree', '')} | {steps} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=Path, default=ROOT / "jobs" / "image_path.jobs")
    ap.add_argument("--fp32", type=Path, default=ROOT / "eval" / "results_fp32_cpu.json")
    ap.add_argument("--root", type=Path, default=ROOT, help="directory the job list's paths are relative to")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "sim" / "image_path" / "harvest.json")
    ap.add_argument("--md", type=Path, default=ROOT / "eval" / "sim" / "image_path" / "harvest.md")
    a = ap.parse_args()
    jobs = parse_jobs(a.jobs)
    h = {"jobs": str(a.jobs), "fp32": str(a.fp32), "eval": eval_tables(jobs, json.loads(a.fp32.read_text()), a.root),
         "server": server_rows(jobs, a.root), "decode": decode_rows(jobs, a.root)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(h, indent=1) + "\n")
    a.md.write_text(markdown(h))
    print(markdown(h).split("\n\n")[0])


if __name__ == "__main__":
    main()
