"""Per-stage PCC gates for the TTNN port, both profiles (gates: test_pcc_device.gates.json).

Recorded tests check the committed runs against the frozen gates on any host: the ttsim runs (eval/sim/runs) for
MedGemma-4B, the p150a runs (packaging/evidence/p150/<model>/runs) for any other MEDGEMMA_MODEL checkpoint.
Device tests rerun the cheap teacher-forced stages live and need ttnn plus a device or ttsim:
  python -m pytest code/tt_medgemma/tests/test_pcc_device.py -m device
Negative controls must fail the gates: perturbed weights (live and recorded) and the unpatched causal
prefill scored against the patched-prefill gates.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from tt_medgemma.tt import gates as G
from tt_medgemma.weights import MEDGEMMA_4B_IT, active

ROOT = Path(__file__).resolve().parents[3]
IS_4B = active() == MEDGEMMA_4B_IT
RUNS = ROOT / "eval" / "sim" / "runs" if IS_4B else ROOT / "packaging" / "evidence" / "p150" / active().key / "runs"
four_b_records = pytest.mark.skipif(not IS_4B, reason="reads MedGemma-4B's committed ttsim runs and gates")
SAMPLE = "vqa_rad_test_0000"


# Real runs kept as evidence although no gate covers them. Each must stay fully ungated (a frozen gate retires it).
UNGATED_RUNS_4B = {
    "vision_chain_fast_vqa": "chained vision tower from pixels, fast: post_layernorm PCC 0.983 misses the 0.99 chained bar, "
                             "so no chained vision gate was frozen; commit 01cf169 had already dropped the plan's chained "
                             "per-block (0.99) and projector (0.999) bars after the CPU bf16 drift reference",
    "decode_accurate_cxr": "accurate KV decode, chest X-ray prompt: top-1 misses fp32 at the prefill and at decode step 6 "
                           "(7 of 8 decode steps agree), so it is not green and no decode gate was frozen from it",
    "vision_chain_fast_cxr": "chained vision tower from pixels, fast, chest X-ray: a diagnostic for the server's first "
                             "token (post_layernorm 0.998, projector 0.996); no fast chained gate exists because the "
                             "VQA-RAD chain misses the 0.99 bar, and one image's run does not freeze one",
    "decode_fast_cxr_devfeat": "fast decoder on the fast tower's chest X-ray features (decode-e2e): a diagnostic, "
                               "top-1 ties fp32's 'Okay' and resolves to 'Based', so it is not green and freezes nothing",
    "decode_fast_long_text": "fast 34-layer decode past the 1024-token window against an fp32 CPU decode reference: "
                             "green (3/3 top-1), but long_text has no frozen decode gate; freezing one is the owner's call",
}
# MedGemma-1.5-4B runs that missed a design target or fp32's top-1 in the runs its gates froze from, so froze nothing.
# Its logits span less than MedGemma-4B's, so the same hidden-state error costs more logits PCC.
_FROZE_NOTHING = "missed a design target or fp32's top-1 in the runs the gates froze from, so it froze no gate"
UNGATED_RUNS_1_5 = {name: f"{what}: {_FROZE_NOTHING}" for name, what in {
    "decode_fast_text": "fast KV decode, text prompt",
    "decode_accurate_text": "accurate KV decode, text prompt",
    "decode_fast_vqa": "fast KV decode, VQA-RAD image prompt",
    "decode_accurate_vqa": "accurate KV decode, VQA-RAD image prompt",
    "decode_fast_cxr": "fast KV decode, chest X-ray prompt",
    "decode_accurate_cxr": "accurate KV decode, chest X-ray prompt",
    "decode_fast_long_text": "fast decode past the 1024-token window",
    "decode_accurate_long_text": "accurate decode past the 1024-token window",
    "decoder_chain_accurate_image_vqa": "accurate 34-layer prefill from fp32 image features",
    "decoder_e2e_accurate_image_vqa": "accurate whole forward from pixels",
    "vision_chain_fast_vqa": "chained vision tower from pixels, fast, as on MedGemma-4B",
}.items()}
UNGATED_RUNS_1_5["vision_chain_fast_cxr"] = (
    "chained vision tower from pixels, fast, chest X-ray: no fast chained gate exists because the VQA-RAD chain misses "
    "the 0.99 bar, and one image's run does not freeze one (as on MedGemma-4B)")
# Controls of a family that froze no gate for MedGemma-1.5-4B: nothing for them to fail.
CONTROLS_WITHOUT_GATES_1_5 = {
    "negctl_decode_fast_text_pos1": "no decode gate was frozen (every decode run missed a bar or fp32's top-1)",
    "negctl_decode_accurate_text_pos1": "no decode gate was frozen (every decode run missed a bar or fp32's top-1)",
    "negctl_vision_chain_fast_perturbed": "no fast chained vision gate was frozen",
    "decoder_chain_accurate_causal_vqa": "no accurate chained decoder gate was frozen",
}
UNGATED_RUNS = UNGATED_RUNS_4B if IS_4B else UNGATED_RUNS_1_5
CONTROLS_WITHOUT_GATES = {} if IS_4B else CONTROLS_WITHOUT_GATES_1_5


def finished(p):
    """A run that wrote its `done` event; a run still on the simulator (or killed) is not a result."""
    return '"event": "done"' in p.read_text()


def run_files(pred):
    return [p for p in sorted(RUNS.glob("*.jsonl")) if (rows := G.read_run(p)) and pred(rows) and finished(p)]


def real(rows):
    return not any("negative_control" in r or r.get("mask") == "causal" for r in rows)


def test_gates_are_frozen_for_both_profiles():
    g = G.load()
    for profile in ("accurate", "fast"):
        assert any(k.startswith("chain") for k in g["gates"].get(profile, {})), f"no chain gates frozen for {profile}"


@pytest.mark.parametrize("run", run_files(real), ids=lambda p: p.stem)
def test_recorded_run_passes_gates(run):
    rows = G.read_run(run)
    assert {r["tt_metal"] for r in rows} == {"18b718f8"}, "runs must come from the pinned tt-metal"
    assert not G.violations(rows, G.load())
    missing = ungated(rows)
    if run.stem in UNGATED_RUNS and len(missing) == len(rows):
        pytest.xfail(UNGATED_RUNS[run.stem])
    assert not missing, f"{len(missing)} of {len(rows)} rows have no gate, so this run proves nothing: {missing[:3]}"
    assert not G.top1_violations(G.read_records(run))


def records_at(run, stage, sample):
    """The stage row and its logits event for `stage` in a committed run, relabelled to `sample`."""
    return [dict(r, sample=sample) for r in G.read_records(RUNS / run)
            if r.get("stage") == stage or (r.get("event") == "logits" and r.get("for_stage") == stage)]


@four_b_records
def test_top1_flip_fails_although_pcc_gates_pass():
    """accurate chest X-ray decode step 06 picks 2471 for fp32's 15350 at PCC 0.998308 / NRMSE 0.0788, inside the gate
    frozen for the gated text prompt's step 06 (0.99558 / 0.0969). PCC and NRMSE alone pass it; the top-1 check must not."""
    flip = records_at("decode_accurate_cxr.jsonl", "decode.step06.logits", "medqa_test_0000_text")
    assert len(flip) == 2
    assert not G.violations([r for r in flip if "stage" in r], G.load())
    assert any("top-1" in v for v in G.top1_violations(flip))


@four_b_records
def test_missing_top1_events_fail():
    recs = G.read_records(RUNS / "decode_accurate_text.jsonl")
    assert not G.top1_violations(recs)
    no_step = [r for r in recs if r.get("for_stage") != "decode.step06.logits"]
    assert any("decode.step06.logits" in v for v in G.top1_violations(no_step))
    no_greedy = [r for r in recs if r.get("event") != "greedy"]
    assert any("greedy" in v for v in G.top1_violations(no_greedy))
    b = [dict(r, sample="b") for r in no_greedy if r.get("event") not in ("built", "done")]
    assert any("greedy" in v and "b" in v.split() for v in G.top1_violations(recs + b))
    gap = [r for r in recs if "decode.step06.logits" not in (r.get("stage"), r.get("for_stage"))]
    assert any("decode.step06.logits" in v for v in G.top1_violations(gap))


@four_b_records
def test_appended_rerun_does_not_borrow_an_earlier_runs_events():
    """run_decode_steps.py appends to its log, so each built..done run must carry its own logits and greedy events."""
    recs = G.read_records(RUNS / "decode_accurate_text.jsonl")
    rerun = [r for r in recs if r.get("event") not in ("logits", "greedy")]
    assert any("decode.step01.logits" in v for v in G.top1_violations(recs + rerun))
    assert any("greedy" in v for v in G.top1_violations(recs + rerun))


@four_b_records
def test_later_agreeing_event_does_not_hide_an_earlier_flip():
    """A rerun appended to the same log (run_decode_steps.py opens it with 'a') or a second sample in one file must not
    let a later agreeing logits event for the same stage overwrite an earlier flip."""
    flip = records_at("decode_accurate_cxr.jsonl", "decode.step06.logits", "medqa_test_0000_text")
    agree = [dict(e, top1_tt=e["top1_ref"], top1_agree=True) for e in flip if e.get("event") == "logits"]
    assert any("top-1" in v for v in G.top1_violations(flip + agree))
    other = [dict(r, sample="other_sample") for r in agree]
    assert any("top-1" in v for v in G.top1_violations(flip + other))


@four_b_records
def test_logits_event_must_match_its_sample():
    """A logits event recorded for one sample does not cover the same stage of another sample."""
    recs = records_at("decode_accurate_text.jsonl", "decode.step06.logits", "a")
    stage_b = [dict(r, sample="b") for r in recs if "stage" in r]
    assert any("decode.step06.logits" in v for v in G.top1_violations(recs + stage_b))


def test_frozen_from_runs_exist():
    for slot, paths in G.load()["frozen_from"].items():
        for path in paths:
            assert (ROOT / path).is_file(), f"{slot} was frozen from {path}, which is gone"


@pytest.mark.parametrize("run", run_files(lambda rows: any("negative_control" in r for r in rows)), ids=lambda p: p.stem)
def test_recorded_negative_control_fails_gates(run):
    if run.stem in CONTROLS_WITHOUT_GATES:
        pytest.xfail(CONTROLS_WITHOUT_GATES[run.stem])
    rows = G.read_run(run)
    assert any(G.mode(r) and G.load()["gates"].get(r["profile"], {}).get(G.mode(r), {}).get(G.key(r)) for r in rows), \
        "negative control touches no gated stage"
    assert G.violations(rows, G.load()), "perturbed weights passed the gates"


@pytest.mark.parametrize("run", run_files(lambda rows: any(r.get("mask") == "causal" for r in rows)), ids=lambda p: p.stem)
def test_unpatched_causal_prefill_fails_patched_gates(run):
    if run.stem in CONTROLS_WITHOUT_GATES:
        pytest.xfail(CONTROLS_WITHOUT_GATES[run.stem])
    rows = [dict(r, mask="image") for r in G.read_run(run)]
    assert G.violations(rows, G.load()), "tt-metal's causal image prefill passed the bidirectional-mask gates"


@four_b_records
def test_sim_results_tables_are_generated_from_the_runs():
    report = ROOT / "dev" / "sim_report.py"
    if not report.is_file():
        pytest.skip("dev/ is not part of the package")
    out = subprocess.run([sys.executable, str(report), "check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


HAS_TTNN = importlib.util.find_spec("ttnn") is not None
device = pytest.mark.skipif(not HAS_TTNN, reason="needs ttnn and a p150 or ttsim")


def live(tmp_path, script, *args):
    out = tmp_path / "run.jsonl"
    subprocess.run([sys.executable, str(ROOT / "code" / "scripts" / script), *args, "--out", str(out)], check=True)
    return G.read_run(out)


def ungated(rows):
    gates = G.load()["gates"]
    return [G.key(r) for r in rows if not gates.get(r["profile"], {}).get(G.mode(r), {}).get(G.key(r))]


@pytest.mark.device
@device
@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_live_vision_head(tmp_path, profile):
    rows = live(tmp_path, "run_vision_stages.py", "--profile", profile, "--mode", "teacher", "--layers", "none", "--with-head")
    assert {r["stage"] for r in rows} == {"vision.post_layernorm", "mm_projector"} and not ungated(rows)
    assert not G.violations(rows, G.load())


@pytest.mark.device
@device
@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_live_decoder_layer0_and_head(tmp_path, profile):
    rows = live(tmp_path, "run_decoder_stages.py", "--profile", profile, "--mode", "teacher", "--mask", "image",
                "--layers", "0", "--with-head")
    assert {r["stage"] for r in rows} == {"decoder.layer00", "decoder.final_norm", "prefill.logits_last"} and not ungated(rows)
    assert not G.violations(rows, G.load())


@pytest.mark.device
@device
@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_live_perturbed_decoder_fails(tmp_path, profile):
    rows = live(tmp_path, "run_decoder_stages.py", "--profile", profile, "--mode", "teacher", "--mask", "image",
                "--layers", "0", "--perturb-weights", "0.05")
    rows = [{k: v for k, v in r.items() if k != "negative_control"} for r in rows]
    assert not ungated(rows) and G.violations(rows, G.load())


def logits_pcc(run):
    rows = [r for r in G.read_run(run) if r["stage"] == "prefill.logits_last" and r.get("rows", "all") == "all"]
    return rows[0]["pcc"] if rows else None


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_image_mask_patch_improves_device_last_token_logits(profile):
    """patches/0001 on device: full 34-layer prefill with the image-block mask lands closer to HF fp32 than
    tt-metal's causal prefill on the same sample, profile and golden embeddings."""
    image, causal = (RUNS / f"decoder_chain_{profile}_{m}_vqa.jsonl" for m in ("image", "causal"))
    if not (image.exists() and causal.exists() and logits_pcc(image) and logits_pcc(causal)):
        pytest.skip("needs both recorded full chains")
    assert logits_pcc(image) > logits_pcc(causal), (logits_pcc(image), logits_pcc(causal))
