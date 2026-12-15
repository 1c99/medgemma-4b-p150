"""Per-stage PCC gates: read stage JSONL runs, check them against the frozen gates, freeze from a green run.

A gate is keyed by (profile, mode, sample, stage, rows). Freezing writes pcc_min = 1 - 1.5 * (1 - pcc), floored to
1e-5, and nrmse_max = 1.5 * nrmse, ceiled to 1e-4. A run is green only if every stage meets its design
target (DESIGN_TARGET) first. Freezing never loosens an existing gate.

KV decode gates (mode "decode") are their own family in test_decode_device.gates.json: the per-stage gates file is
frozen and decode freezes never rewrite it. Chained vision gates (mode "chain", vision stages) freeze into
test_vision_chain_device.gates.json for the same reason. `load()` merges the files gate by gate.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from tt_medgemma.weights import per_model

GATES = per_model(Path(__file__).resolve().parents[1] / "tests" / "test_pcc_device.gates.json")
DECODE_GATES = GATES.with_name("test_decode_device.gates.json")
VISION_CHAIN_GATES = GATES.with_name("test_vision_chain_device.gates.json")

# Design targets, the bar for "first green run". fast trades precision for speed, so its bar is the end-output
# bar (0.99 per block/layer, 0.98 on logits).
DESIGN_TARGET = {
    "accurate": {"vision.embeddings": 0.9999, "vision.early": 0.999, "vision.layer": 0.99, "vision.post_layernorm": 0.99,
                 "mm_projector": 0.999, "decoder.layer": 0.995, "decoder.final_norm": 0.99, "prefill.logits_last": 0.99},
    "fast": {"vision.embeddings": 0.999, "vision.early": 0.99, "vision.layer": 0.99, "vision.post_layernorm": 0.99,
             "mm_projector": 0.99, "decoder.layer": 0.99, "decoder.final_norm": 0.98, "prefill.logits_last": 0.98},
}


def design_target(profile: str, stage: str, mode: str = "teacher") -> float | None:
    """tt-model-bringup's 0.995 per decoder layer is a teacher-forced (isolated layer) bar; the chained decoder's
    bar is on prefill.logits_last only. Chained decoder layers and the chained final norm carry
    every upstream layer's error and have no design bar (None); they are still frozen as regression gates.

    The chained vision tower keeps two chained bars, the first 4 blocks and post_layernorm. Its other
    per-module bars (0.99 per block, 0.999 projector) are teacher-forced bars: HF's own bf16 tower on CPU, chained
    from pixels, scores 0.9872 at block 13 and 0.9895 at mm_projector (eval/cpu_bf16_vision_drift.json).

    KV decode steps (`decode.stepNN.logits`) carry the plan's logits bar, plus top-1 agreement at every step (freeze)."""
    t = DESIGN_TARGET[profile]
    if stage.startswith("decode.step"):
        return t["prefill.logits_last"]
    chained = not mode.startswith("teacher")
    if stage.startswith("vision.layer"):
        return t["vision.early"] if int(stage[-2:]) < 4 else (None if chained else t["vision.layer"])
    if chained and (stage.startswith("decoder.") or stage == "mm_projector"):
        return None
    if stage.startswith("decoder.layer"):
        return t["decoder.layer"]
    return t[stage]


def read_run(path: Path) -> list[dict]:
    return [r for r in map(json.loads, Path(path).read_text().splitlines()) if "stage" in r and "profile" in r]


def read_records(path: Path) -> list[dict]:
    """Every JSON line of a run: stage rows and events."""
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def runs(records: list[dict]) -> list[list[dict]]:
    """Split a log into its runs. Run writers append, so every `built` event starts a new run, unless a
    `resumed` event follows it (a resumed run continues the one before it)."""
    out: list[list[dict]] = [[]]
    for i, r in enumerate(records):
        nxt = records[i + 1] if i + 1 < len(records) else {}
        if r.get("event") == "built" and nxt.get("event") != "resumed" and out[-1]:
            out.append([])
        out[-1].append(r)
    return out


def top1_violations(records: list[dict]) -> list[str]:
    """Top-1 agreement with fp32, which PCC and NRMSE do not see, checked within each run of the log (`runs`). In
    chain and decode runs every logits stage (prefill.logits_last, decode.stepNN.logits) needs a logits event for the
    same sample, and every logits event must agree (a later agreeing event never hides an earlier flip). A decode run
    needs every stage its built event declares (prefill plus steps 1..N), and each of its samples needs a greedy
    event that agrees. Teacher-forced runs record no top-1."""
    return [v for run in runs(records) for v in _top1_run(run)]


def _top1_run(records: list[dict]) -> list[str]:
    stages = [r for r in records if "stage" in r and r.get("rows", "all") == "all" and r.get("mode") in ("chain", "decode")
              and (r["stage"] == "prefill.logits_last" or r["stage"].startswith("decode.step"))]
    logits = [e for e in records if e.get("event") == "logits"]
    seen = {(e.get("sample"), e.get("for_stage", "prefill.logits_last")) for e in logits}
    greedy = [e for e in records if e.get("event") == "greedy"]
    bad = [f"no logits event for {r['sample']} {r['stage']}" for r in stages if (r.get("sample"), r["stage"]) not in seen]
    bad += [f"{e.get('sample')} {e.get('for_stage', 'prefill.logits_last')}: top-1 {e['top1_tt']} != fp32 {e['top1_ref']}"
            for e in logits if not e["top1_agree"]]
    decode = {r.get("sample") for r in stages if r["mode"] == "decode"}
    steps = [e["steps"] for e in records if e.get("event") == "built" and "steps" in e]
    have = {(r.get("sample"), r["stage"]) for r in stages}
    for sample in sorted(decode, key=str):
        if not steps:
            bad.append(f"no built event declaring the decode steps for {sample}")
        want = ["prefill.logits_last"] + [f"decode.step{k:02d}.logits" for k in range(1, max(steps, default=0) + 1)]
        bad += [f"no stage row for {sample} {st}" for st in want if (sample, st) not in have]
        if not any(e.get("sample") == sample for e in greedy):
            bad.append(f"no greedy event for {sample} in a decode run")
    bad += [f"greedy top-1 {e['greedy_tt']} != fp32 {e['greedy_ref']}" for e in greedy if not e["all_top1_agree"]]
    return bad


def key(r: dict) -> str:
    return f"{r['sample']}|{r['stage']}|{r.get('rows', 'all')}"


def mode(r: dict) -> str:
    """chain / teacher, plus -e2e when the decoder ran on device vision features, -causal for unpatched prefill."""
    m = r["mode"] + ("-e2e" if r.get("input", "").startswith("device") else "")
    return m + ("-causal" if r.get("mask") == "causal" else "")


def read_gates(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"rule": __doc__.strip(), "gates": {}, "frozen_from": {}}


def load() -> dict:
    g = read_gates(GATES)
    for d in (read_gates(DECODE_GATES), read_gates(VISION_CHAIN_GATES)):
        for profile, modes in d["gates"].items():
            for m, keys in modes.items():
                g["gates"].setdefault(profile, {}).setdefault(m, {}).update(keys)
        for k, runs in d["frozen_from"].items():
            g["frozen_from"].setdefault(k, []).extend(runs)
    return g


def gates_file(rows: list[dict]) -> Path:
    if mode(rows[0]) == "decode":
        return DECODE_GATES
    if mode(rows[0]) == "chain" and all(r["stage"].startswith("vision.") or r["stage"] == "mm_projector" for r in rows):
        return VISION_CHAIN_GATES
    return GATES


def violations(rows: list[dict], gates: dict) -> list[str]:
    """Every gated (stage, rows) present in `rows` that misses its gate. A NaN PCC or NRMSE always fails."""
    bad = []
    for r in rows:
        g = gates["gates"].get(r["profile"], {}).get(mode(r), {}).get(key(r))
        if g is None:
            continue
        if not (r["pcc"] >= g["pcc_min"] and r["nrmse"] <= g["nrmse_max"]):
            bad.append(f"{r['profile']}/{mode(r)}/{key(r)}: pcc {r['pcc']:.6f} (min {g['pcc_min']}), "
                       f"nrmse {r['nrmse']:.4f} (max {g['nrmse_max']})")
    return bad


def freeze(run: Path) -> dict:
    rows = read_run(run)
    assert rows and not any("negative_control" in r for r in rows), "freeze only from a real run"
    assert not any(r.get("mask") == "causal" for r in rows), "the unpatched causal path is the bug, never a gate"
    targets = [(r, design_target(r["profile"], r["stage"], mode(r))) for r in rows if r.get("rows", "all") == "all"]
    below = [f"{key(r)} {r['pcc']:.6f} < {t}" for r, t in targets if t is not None and not r["pcc"] >= t]
    below += top1_violations(read_records(run))
    assert not below, "not a green run:\n" + "\n".join(below)
    path = gates_file(rows)
    g = read_gates(path)
    for r in rows:
        slot = g["gates"].setdefault(r["profile"], {}).setdefault(mode(r), {})
        new = {"pcc_min": math.floor((1 - 1.5 * (1 - r["pcc"])) * 1e5) / 1e5,
               "nrmse_max": math.ceil(1.5 * r["nrmse"] * 1e4) / 1e4}
        old = slot.get(key(r))
        if old is not None:
            new = {"pcc_min": max(old["pcc_min"], new["pcc_min"]), "nrmse_max": min(old["nrmse_max"], new["nrmse_max"])}
        slot[key(r)] = new
    g["frozen_from"].setdefault(f"{rows[0]['profile']}/{mode(rows[0])}", []).append(str(run))
    path.write_text(json.dumps(g, indent=1, sort_keys=True) + "\n")
    return g
