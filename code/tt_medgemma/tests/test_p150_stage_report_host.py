"""p150_stage_report.py on committed ttsim runs: real runs pass the frozen gates, negative controls fail them, a run
that misses a gate is reported failing, and each p150 stage sits next to the ttsim value of the same stage."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SIM = REPO / "eval" / "sim" / "runs"


@pytest.fixture(scope="module")
def rep():
    spec = importlib.util.spec_from_file_location("p150_stage_report", REPO / "code" / "scripts" / "p150_stage_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def copy(tmp_path, *stems):
    for s in stems:
        shutil.copy(SIM / f"{s}.jsonl", tmp_path / f"{s}.jsonl")
    return tmp_path


def test_a_real_run_inside_its_gates_passes(rep, tmp_path):
    r = rep.report(copy(tmp_path, "decoder_teacher_fast_image_vqa"), SIM)["runs"]["decoder_teacher_fast_image_vqa"]
    assert r["verdict"] == "pass" and r["gated"] > 0 and not r["violations"]


def test_a_negative_control_that_fails_its_gates_is_the_expected_result(rep, tmp_path):
    r = rep.report(copy(tmp_path, "negctl_vision_teacher_fast_perturbed"), SIM)["runs"]["negctl_vision_teacher_fast_perturbed"]
    assert r["verdict"] == "negative control fails its gates" and r["violations"]


def test_a_run_below_a_gate_fails(rep, tmp_path):
    src = SIM / "decoder_teacher_fast_image_vqa.jsonl"
    rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
    for r in rows:
        if r.get("stage") == "decoder.layer00":
            r["pcc"] = 0.5
    (tmp_path / src.name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    r = rep.report(tmp_path, SIM)["runs"]["decoder_teacher_fast_image_vqa"]
    assert r["verdict"] == "FAIL" and any("decoder.layer00" in v for v in r["violations"])


def test_an_ungated_decode_run_whose_top1_flips_is_reported_and_fails_the_exit_code(rep, tmp_path, monkeypatch):
    runs = copy(tmp_path, "decode_accurate_cxr")
    r = rep.report(runs, SIM)["runs"]["decode_accurate_cxr"]
    assert r["gated"] == 0 and r["top1_violations"]
    assert r["verdict"] == "ungated, top-1 mismatch"
    monkeypatch.setattr("sys.argv", ["p150_stage_report.py", "--runs", str(runs), "--sim", str(SIM)])
    assert rep.main() == 1


def test_each_stage_is_listed_next_to_the_ttsim_value(rep, tmp_path):
    out = rep.report(copy(tmp_path, "vision_teacher_fast_vqa"), SIM)
    row = next(s for s in out["stages"] if s["run"] == "vision_teacher_fast_vqa" and s["stage"] == "vision.layer00")
    assert row["p150_pcc"] == row["ttsim_pcc"] and row["gate_pcc_min"] is not None
    assert "vision.layer00" in rep.markdown(out)


def test_a_run_without_its_done_event_is_not_a_pass(rep, tmp_path):
    """An interrupted run that already wrote passing gated rows is not evidence."""
    src = SIM / "decoder_teacher_fast_image_vqa.jsonl"
    lines = [x for x in src.read_text().splitlines() if x.strip() and '"event": "done"' not in x]
    (tmp_path / src.name).write_text("\n".join(lines) + "\n")
    r = rep.report(tmp_path, SIM)["runs"]["decoder_teacher_fast_image_vqa"]
    assert r["verdict"] == "unfinished" and not r["finished"]


def test_a_negative_control_with_no_gated_stage_is_not_reported_as_passing(rep, tmp_path):
    """A control of a family that froze no gate has nothing to fail: neither a broken control nor a working one."""
    src = SIM / "negctl_vision_teacher_fast_perturbed.jsonl"
    rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
    for r in rows:
        if "sample" in r:
            r["sample"] = "no_gate_for_this_sample"
    (tmp_path / src.name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    r = rep.report(tmp_path, SIM)["runs"][src.stem]
    assert r["gated"] == 0 and r["verdict"] == "negative control, no gate to fail"
