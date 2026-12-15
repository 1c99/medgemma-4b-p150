"""Freeze tests/test_e2e_device.gates.json from committed ttsim runs, or check that it matches them.

    python code/scripts/freeze_e2e_gates.py           # write: add gates whose runs exist; never loosen one
    python code/scripts/freeze_e2e_gates.py --check   # exit 1 if a gate's threshold, direction, metric, value, n
                                                      # or sources differ from this script and its runs

N 1-3 gates (unprefixed keys, ttsim): thresholds are fixed here before any run is read: answer agreement and
first-token agreement with fp32 CPU must be 1.0 on every item run, the greedy-token-agreement bar of the full model in
the porting plan. A gate whose runs miss the threshold is not frozen.

N=100 gates (``<profile>:<split>.<task>_answer_agreement``, owner decision): frozen from the committed
p150a full-split runs (packaging/evidence/p150/eval_full/) against the committed fp32 CPU reference, per profile, split
and task. The 1.0 bar misses at N=100, so each threshold follows the per-stage margin rule of tt/gates.py:
1 - 1.5 * (1 - value), floored to 1e-5. The answer normalisation is test_e2e_device.answers.

Run files live in eval/sim/ and packaging/evidence/ of the source repo (not shipped).
"""

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from tt_medgemma.weights import MEDGEMMA_4B_IT, active, per_model  # noqa: E402

IS_4B = active() == MEDGEMMA_4B_IT
GATES = per_model(ROOT / "code" / "tt_medgemma" / "tests" / "test_e2e_device.gates.json")
FP32 = per_model(Path("eval/results_fp32_cpu.json")).as_posix()
THRESHOLDS = {"sample.first_token_match": 1.0, "gate.answer_agreement": 1.0, "heldout.answer_agreement": 1.0,
              "gate.letter_logit_pcc": 0.9, "heldout.letter_logit_pcc": 0.9}
SOURCES = {
    "sample.first_token_match": ["packaging/evidence/sim_tt.fast.smoke.json", "eval/sim/eval_tt_fast_vqa_rad_row0_ids.json"],
    "gate.answer_agreement": ["eval/sim/eval_tt_fast_medqa_gate2.json", "eval/sim/eval_tt_fast_vqa_rad_row0.json"],
    "heldout.answer_agreement": ["eval/sim/eval_tt_fast_medqa_heldout1.json"],
    "gate.letter_logit_pcc": ["eval/sim/eval_tt_fast_medqa_gate2.json"],
    "heldout.letter_logit_pcc": ["eval/sim/eval_tt_fast_medqa_heldout1.json"],
}
N100_PROFILES, N100_SPLITS = ("fast", "accurate"), ("gate", "heldout")
N100_SOURCE = ("packaging/evidence/p150/eval_full" if IS_4B else f"packaging/evidence/p150/{active().key}/eval_full") \
    + "/results_tt_{profile}_{split}.json"
if not IS_4B:  # the N 1-3 gates froze from MedGemma-4B ttsim runs; another checkpoint has the N=100 set only
    SOURCES = {}
NOTE = ("Frozen at the first green run; never loosen. fast profile on ttsim (tt-metal 18b718f8). N at freeze: "
        "sample = 2 (text_question through the server, vqa_rad_test_0000 through eval.py with the device vision "
        "features of the same pixels), gate = 3 (MedQA rows 310, 328; VQA-RAD row 0), heldout = {heldout_n} (MedQA). "
        "Thresholds were set before the runs were read (code/scripts/freeze_e2e_gates.py), except letter_logit_pcc: "
        "added 2026-10-26 (review N-I4) and frozen from the existing committed runs above (per-item PCC 0.9318, "
        "0.9803 on gate rows 310, 328; 0.9642 on held-out row 1005); 0.9 is the round bar below their minimum. "
        "Random 4-vectors reach PCC 0.9 about 5% of the time per item. With N = 1 to 3, answer agreement alone cannot "
        "tell a broken net from chance: argmax of NaN or constant letter logits is 'A', the fp32 answer of gate row "
        "310. N=100 gates ('<profile>:<split>.<task>_answer_agreement', owner decision 2026-12-02): frozen from the "
        "committed p150a full-split runs (packaging/evidence/p150/eval_full/, tt-metal 18b718f8, 100 rows per split "
        "and task) against eval/results_fp32_cpu.json, threshold 1 - 1.5 * (1 - value) floored to 1e-5; "
        "test_e2e_device applies them at MEDGEMMA_E2E_N=100 only, and the N 1-3 gates above at N 1-3 only.")

NOTE_OTHER = ("Frozen at the first green run; never loosen. {model}: N=100 gates only ('<profile>:<split>.<task>_answer_"
              "agreement'), frozen from its committed p150a full-split runs (packaging/evidence/p150/{model}/eval_full/, "
              "tt-metal 18b718f8, 100 rows per split and task) against {fp32}, threshold 1 - 1.5 * (1 - value) floored "
              "to 1e-5; test_e2e_device applies them at MEDGEMMA_E2E_N=100 with MEDGEMMA_MODEL={model}.")


def norm(task: str, pred):
    return pred.strip().split()[0].strip(".,").lower() if task == "vqa_rad" and pred else pred


def eval_items(path: Path) -> list:
    d = json.loads(path.read_text())
    return [(split, task, it) for split, tasks in d["splits"].items() for task, b in tasks.items() for it in b["items"]]


def agreement(paths: list) -> tuple:
    fp32 = {(s, t, it["row"]): norm(t, it["pred"]) for s, t, it in eval_items(ROOT / FP32)}
    pairs = [(fp32[(s, t, it["row"])], norm(t, it["pred"])) for p in paths for s, t, it in eval_items(p)]
    return sum(a == b for a, b in pairs) / len(pairs), len(pairs)


def first_token(paths: list) -> tuple:
    vals = []
    for p in paths:
        d = json.loads(p.read_text())
        if "reference_metrics" in d:  # a server smoke run against <sample>.reference.json
            vals.append(d["reference_metrics"]["first_token_match"])
        else:  # eval.py on the image sample: its first generated token id against the reference's
            ref = json.loads((ROOT / "code/tt_medgemma/samples/vqa_rad_test_0000.reference.json").read_text())
            vals += [float(it["token_ids"][0] == ref["token_ids"][0]) for _, _, it in eval_items(p)]
    return min(vals), len(vals)


def letter_pcc(paths: list) -> tuple:
    import torch

    from tt_medgemma.tt.compare import pcc

    fp32 = {(s, it["row"]): it["letter_logits"] for s, t, it in eval_items(ROOT / FP32) if t == "medqa"}
    vals = [pcc(torch.tensor(it["letter_logits"]), torch.tensor(fp32[(s, it["row"])]))
            for p in paths for s, t, it in eval_items(p) if t == "medqa"]
    return min(vals), len(vals)


def margin(value: float) -> float:
    return math.floor(round((1 - 1.5 * (1 - value)) * 1e5, 6)) / 1e5


def measure_n100() -> dict:
    from tt_medgemma.tests.test_e2e_device import task_agreement

    fp32 = json.loads((ROOT / FP32).read_text())
    out = {}
    for profile in N100_PROFILES:
        for split in N100_SPLITS:
            rel = N100_SOURCE.format(profile=profile, split=split)
            if not (ROOT / rel).is_file():
                continue
            tt = json.loads((ROOT / rel).read_text())
            for task in ("medqa", "vqa_rad"):
                value = task_agreement(tt, fp32, split, task)
                stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                out[f"{profile}:{split}.{task}_answer_agreement"] = {
                    "profile": profile, "threshold": margin(value), "direction": "min",
                    "metric": f"{task}_answer_agreement", "value_at_freeze": value, "frozen_at": stamp,
                    "n": len(tt["splits"][split][task]["items"]), "sources": [rel], "reference": FP32}
    return out


def measure() -> dict:
    out = measure_n100()
    for key, rels in SOURCES.items():
        paths = [ROOT / r for r in rels]
        if not all(p.is_file() for p in paths):
            continue
        metric = first_token if key.startswith("sample.") else letter_pcc if key.endswith("letter_logit_pcc") else agreement
        value, n = metric(paths)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out[key] = {"threshold": THRESHOLDS[key], "direction": "min", "metric": key.split(".", 1)[1],
                    "value_at_freeze": value, "frozen_at": stamp, "n": n, "sources": rels}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cur = json.loads(GATES.read_text()) if GATES.is_file() else {"version": 1, "gates": {}}
    measured = measure()
    if a.check:
        fields = ("threshold", "direction", "metric", "value_at_freeze", "n", "sources", "profile", "reference")
        bad = [f"{k}.{f}" for k, g in cur["gates"].items() if k in measured for f in fields
               if measured[k].get(f) != g.get(f)]
        missing = [k for k in cur["gates"] if k not in measured]
        print("e2e gates match their runs" if not bad + missing else f"mismatch {bad}, runs missing for {missing}")
        return 1 if bad + missing else 0
    for key, g in measured.items():
        if key in cur["gates"]:
            continue  # frozen once; never re-frozen, never loosened
        if g["value_at_freeze"] < g["threshold"]:
            print(f"not frozen: {key} = {g['value_at_freeze']} misses {g['threshold']}")
            continue
        cur["gates"][key] = g
        print(f"froze {key} = {g['value_at_freeze']} (n={g['n']})")
    heldout_n = cur["gates"].get("heldout.answer_agreement", {}).get("n", "not run")
    note = NOTE.format(heldout_n=heldout_n) if IS_4B else NOTE_OTHER.format(model=active().key, fp32=FP32)
    cur = {"version": 1, "note": note, "gates": dict(sorted(cur["gates"].items()))}
    GATES.write_text(json.dumps(cur, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
