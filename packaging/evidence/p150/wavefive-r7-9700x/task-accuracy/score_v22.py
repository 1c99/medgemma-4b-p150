"""Task accuracy of the clean-room v2 outputs against ground truth, as pre-registered in tt-med
docs/GATES_V2_2_TASK_ADDENDUM.md (commit 578b0eb). Context only: it never changes a v2 verdict.

Run from the repo root with the port code extracted at the commit the addendum names:

    git archive 223d75a code eval/splits.json | tar -x -C <code_root>
    TT_MEDGEMMA_DATA=<data dir> HF_HUB_OFFLINE=1 python score_v22.py --code-root <code_root> \
        --cache eval/cache/v2 --addendum <GATES_V2_2_TASK_ADDENDUM.md at 578b0eb> --out results.json

Arms are re-derived from the saved tensors with eval.py's extraction rules, never from logs. A file whose sha256
differs from the addendum voids its rows. Statistics follow addendum section 3; row order follows section 5.

Post-fix outputs (addendum section 7): the same rules, with the sha256 read from the dated note committed before
scoring, and the device arms read from the post-fix cache folder:

    python score_v22.py ... --cache eval/cache/v2 --device-cache eval/cache/v2/fix-2026-12-17-canon \
        --hashes-note <tt-med docs/GATES_V2_2_NOTE_2026-12-17.md at 79c6297> --hashes-note-commit 79c6297... \
        --items-precision 0 --out post-fix-2026-12-17/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

SEED = 20261217
B = 10_000
CKPTS = (("4b-it", ("gate", "heldout")), ("1.5-4b-it", ("gate-1.5", "heldout-1.5")))
METRICS = (("medqa_accuracy", True), ("vqa_rad_closed_accuracy", True), ("vqa_rad_open_em", True),
           ("vqa_rad_open_f1", False))
PROFILES = ("accurate", "fast")
ARMS = ("fp32", "bf16", "device.accurate", "device.fast")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def addendum_hashes(text: str) -> dict[str, str]:
    """The medgemma-4b table of addendum section 6 (from its heading up to the medgemma-2 heading)."""
    sec = text.split("**medgemma-4b-p150**", 1)[1].split("**medgemma-2-p150**", 1)[0]
    return dict(re.findall(r"^\| ([^|]+?) \| ([0-9a-f]{64}) \|$", sec, flags=re.M))


def note_hashes(text: str) -> dict[str, str]:
    """The file table of a section-7 dated note (its section 2)."""
    sec = text.split("## 2.", 1)[1].split("## 3.", 1)[0]
    return dict(re.findall(r"^\| ([^|]+?) \| ([0-9a-f]{64}) \|$", sec, flags=re.M))


def mcnemar(ref: np.ndarray, arm: np.ndarray) -> dict:
    from scipy.stats import binomtest

    b = int(np.sum((ref == 1) & (arm == 0)))  # ref right, arm wrong
    c = int(np.sum((ref == 0) & (arm == 1)))  # ref wrong, arm right
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
    return {"b_ref_right_arm_wrong": b, "c_ref_wrong_arm_right": c, "p": p}


def row_stats(fp32: np.ndarray, bf16: np.ndarray, dev: np.ndarray, binary: bool) -> dict:
    n = len(fp32)
    rng = np.random.default_rng(SEED)  # one generator per row, created in section-5 row order
    idx = rng.integers(0, n, size=(B, n))
    d_bs = dev[idx].mean(1) - fp32[idx].mean(1)
    r_bs = bf16[idx].mean(1) - fp32[idx].mean(1)
    acc = {"fp32": float(fp32.mean()), "bf16": float(bf16.mean()), "device": float(dev.mean())}
    d, r = acc["device"] - acc["fp32"], acc["bf16"] - acc["fp32"]
    ci = [float(x) for x in np.percentile(d_bs, [2.5, 97.5])]
    ci_r = [float(x) for x in np.percentile(r_bs, [2.5, 97.5])]
    t = max(1.5 * abs(r), 0.02)
    eps = 1e-12  # float rounding of k/N differences only
    parity = ci[0] >= -t - eps and ci[1] <= t + eps
    out = {"n": n, "acc": acc, "device_minus_fp32": d, "device_minus_fp32_ci95": ci,
           "bf16_minus_fp32": r, "bf16_minus_fp32_ci95": ci_r, "T": t,
           "label": "task parity" if parity else "task parity not shown"}
    if binary:
        out["mcnemar_device_vs_fp32"] = mcnemar(fp32, dev)
        out["mcnemar_bf16_vs_fp32"] = mcnemar(fp32, bf16)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--addendum", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--addendum-commit", required=True)
    ap.add_argument("--code-commit", required=True)
    ap.add_argument("--device-cache", help="folder of the device arms (default: --cache)")
    ap.add_argument("--hashes-note", help="section-7 dated note whose table replaces the addendum's sha256")
    ap.add_argument("--hashes-note-commit")
    ap.add_argument("--items-precision", type=int, default=6, help="decimals of the items audit; 0 = full precision")
    a = ap.parse_args()

    code_root = Path(a.code_root).resolve()
    sys.path.insert(0, str(code_root / "code" / "scripts"))
    sys.path.insert(0, str(code_root / "code"))
    import torch
    from safetensors.torch import load_file

    import eval as ev  # noqa: E402  (the port's eval.py at the addendum's commit)
    from tt_medgemma.host import postprocess as post
    from tt_medgemma.reference.model import load_processor
    from tt_medgemma.weights import MEDGEMMA_1_5_4B_IT, MEDGEMMA_4B_IT

    want = note_hashes(Path(a.hashes_note).read_text()) if a.hashes_note else addendum_hashes(Path(a.addendum).read_text())
    cache, dev_cache = Path(a.cache), Path(a.device_cache or a.cache)
    files = {f"{s}.{arm}": (dev_cache if arm.startswith("device.") else cache) / f"{s}.{arm}.safetensors"
             for _, ss in CKPTS for s in ss for arm in ARMS}
    files["medqa test parquet"] = ev.DATA / "medqa/data/test-00000-of-00001.parquet"
    files["vqa-rad test parquet"] = ev.DATA / "vqa-rad/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet"
    assert set(files) == set(want), (sorted(set(files) ^ set(want)))
    hashes = {k: {"sha256": sha256(p), "addendum": want[k]} for k, p in files.items()}
    for v in hashes.values():
        v["match"] = v["sha256"] == v["addendum"]
    void = {k for k, v in hashes.items() if not v["match"]}
    data_void = bool(void & {"medqa test parquet", "vqa-rad test parquet"})

    splits = ev.load_splits()  # asserts eval/splits.json still matches its seed
    medqa, vqa = ev.medqa_rows(), ev.vqa_rad_rows()
    spec_of = {"4b-it": MEDGEMMA_4B_IT, "1.5-4b-it": MEDGEMMA_1_5_4B_IT}

    # per split x arm: per-item scores, in split order
    items: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for ck, ss in CKPTS:
        proc = load_processor(spec_of[ck])
        for s in ss:
            base = s.split("-")[0]
            mrows, vrows = splits["medqa"][base], splits["vqa_rad"][base]
            closed = [bool(post.is_closed(vqa.iloc[r]["answer"])) for r in vrows]
            items[s] = {"_rows": {"medqa": mrows, "vqa_rad": vrows, "closed": closed}}
            for arm in ARMS:
                if f"{s}.{arm}" in void or data_void:
                    continue
                out = load_file(str(files[f"{s}.{arm}"]))
                mq = []
                for r in mrows:
                    gold = medqa.iloc[r]["data"]["Correct Option"]
                    pred = ev.MEDQA_LETTERS[int(out[f"medqa.{r:05d}.letter_logits"].argmax())]
                    mq.append(float(pred == gold))
                cl, em, f1 = [], [], []
                for r, is_c in zip(vrows, closed):
                    gold = vqa.iloc[r]["answer"]
                    text = post.decode(proc, out[f"vqa_rad.{r:05d}.tokens"].long().tolist())
                    if is_c:
                        cl.append(float(post.closed_prediction(text) == post.normalize_answer(gold)))
                    else:
                        em.append(post.exact_match(text, gold))
                        f1.append(post.token_f1(text, gold))
                items[s][arm] = {"medqa_accuracy": np.array(mq), "vqa_rad_closed_accuracy": np.array(cl),
                                 "vqa_rad_open_em": np.array(em), "vqa_rad_open_f1": np.array(f1)}
        del proc

    def vec(ss, arm, metric):
        if any(arm not in items[s] for s in ss):
            return None
        return np.concatenate([items[s][arm][metric] for s in ss])

    rows = []

    def add(kind, ck, ss, split_label, metric, binary, profile):
        f, b, d = vec(ss, "fp32", metric), vec(ss, "bf16", metric), vec(ss, f"device.{profile}", metric)
        row = {"kind": kind, "checkpoint": ck, "split": split_label, "metric": metric, "profile": profile}
        if f is None or b is None or d is None:
            row |= {"label": "not scored: output changed"}
        else:
            row |= row_stats(f, b, d, binary)
        rows.append(row)

    for ck, ss in CKPTS:  # primary: pooled gate + held-out
        for metric, binary in METRICS:
            for profile in PROFILES:
                add("primary", ck, ss, "+".join(ss), metric, binary, profile)
    for ck, ss in CKPTS:  # secondary: per split, gate before held-out
        for metric, binary in METRICS:
            for profile in PROFILES:
                for s in ss:
                    add("secondary", ck, (s,), s, metric, binary, profile)

    def num(x):
        return round(float(x), a.items_precision) if a.items_precision else float(x)

    audit = {s: {"rows": v["_rows"], "per_item": {arm: {m: [num(x) for x in arr]
                                                        for m, arr in v[arm].items()}
                                                  for arm in ARMS if arm in v}}
             for s, v in items.items()}
    res = {
        "schema": "tt-med/task-accuracy-v2.2/v1",
        "port": "medgemma-4b-p150",
        "context_only": "Task accuracy vs ground truth (context, not the v2 verdict). The clean-room v2 verdict "
                        "(cleanroom-v2/results.json) is unchanged; no task result is a gate.",
        "prereg": {"addendum": "tt-med docs/GATES_V2_2_TASK_ADDENDUM.md", "commit": a.addendum_commit,
                   "sha256": sha256(Path(a.addendum))},
        "scored_with": {"port_code_commit": a.code_commit, "extraction": "eval.py MEDQA_LETTERS[argmax(letter_logits)]; "
                        "postprocess.decode / is_closed / closed_prediction / normalize_answer / exact_match / token_f1"},
        "statistics": {"bootstrap": f"paired percentile, {B} resamples, idx = default_rng({SEED}).integers(0, N, "
                                    "size=(B, N)) with one fresh generator per row in section-5 order; the same "
                                    "indices for all three arms",
                       "ci": "2.5th and 97.5th percentiles (numpy default linear)",
                       "label": "task parity iff CI of device-fp32 within [-T, +T], T = max(1.5*|bf16-fp32|, 0.02)",
                       "mcnemar": "exact two-sided binomial on discordant pairs (scipy.stats.binomtest, p=0.5); "
                                  "p = 1 when there is no discordant pair",
                       "multiplicity": "none"},
        **({"hashes_note": {"note": "tt-med docs/GATES_V2_2_NOTE_2026-12-17.md", "commit": a.hashes_note_commit,
                            "sha256": sha256(Path(a.hashes_note)),
                            "device_cache": str(dev_cache), "items_precision": "full"
                            if not a.items_precision else a.items_precision}} if a.hashes_note else {}),
        "inputs": hashes,
        "rows": rows,
        "items": audit,
    }
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"void={sorted(void)} rows={len(rows)}")


if __name__ == "__main__":
    main()
