"""packaging/card_numbers.py p150 tables: built from the committed p150 evidence of the WAVEFIVE test PC, every number
cited to its file."""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
W = "packaging/evidence/p150/wavefive-r7-9700x"
EVIDENCE = REPO / W


@pytest.fixture()
def cn():
    if not (EVIDENCE / "speed" / "p150_fast.jsonl").is_file():
        pytest.skip("no p150 evidence committed")
    spec = importlib.util.spec_from_file_location("card_numbers", REPO / "packaging" / "card_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_the_p150_speed_table_is_the_speed_records_render_and_cites_each_value(cn, profile):
    table = cn.p150_speed_table(profile)
    assert table.startswith(f"| {profile} profile, batch 1 | value |")
    cells = [ln.rsplit("|", 2)[-2].strip() for ln in table.splitlines()[2:]]
    assert cells and all(" ms" in c and "p150" in c for c in cells)
    cited = {t for t, f, _ in cn.sources if f == f"{cn.proot(profile)}/speed/p150_{profile}.jsonl"}
    assert set(cells) <= cited


def test_the_p150_eval_table_has_device_and_fp32_columns_for_both_splits(cn):
    table = cn.p150_eval_table()
    lines = table.splitlines()
    assert lines[0].startswith("| eval | split | this package, fast (p150) | this package, accurate (p150) | fp32 CPU")
    assert any("| gate |" in ln for ln in lines) and any("| held-out |" in ln for ln in lines)
    assert any(f.startswith(f"{W}/eval_full/") for _, f, _ in cn.sources)
    assert "not run" not in table


def test_the_p150_runs_table_counts_passed_tests_and_failed_gates(cn):
    table = cn.p150_runs_table()
    assert "test_pcc_device" in table and "test_e2e_device" in table and "image-mask" in table
    assert "MEDGEMMA_E2E_N=100" in table and "bitwise" in table and "Server smoke" in table
    assert any(f.startswith(f"{W}/") for _, f, _ in cn.sources)


def test_the_p150_runs_table_reports_decode_top1_misses_apart_from_the_gates(cn):
    import json

    rows = {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[2:4]] for ln in cn.p150_runs_table().splitlines()}
    gates = next(v for k, v in rows.items() if k.startswith("Per-stage reruns inside their frozen gates"))
    top1 = next(v for k, v in rows.items() if k.startswith("KV-cache decode reruns with fp32's top-1"))
    for i, p in enumerate(("fast", "accurate")):
        rep = json.loads((REPO / cn.proot(p) / "stage_report.json").read_text())["runs"]
        gated = [v for k, v in rep.items() if f"_{p}_" in k and (v.get("gated") or v.get("negative_control"))]
        decode = [v for k, v in rep.items() if k.startswith(f"decode_{p}_")]
        assert gates[i] == f"{sum(v['verdict'] in ('pass', 'negative control fails its gates') for v in gated)}/{len(gated)}"
        assert top1[i] == f"{sum(not v['top1_violations'] for v in decode)}/{len(decode)}"


def test_the_trace_table_counts_replayed_decode_steps_apart_from_capture_steps(cn):
    import json

    cells = []
    for p in ("fast", "accurate"):
        recs = [json.loads(x) for x in (EVIDENCE / "trace" / f"decode_trace_{p}.jsonl").read_text().splitlines()]
        steps = [r for r in recs if r["event"] == "step"]
        replayed = [r for r in steps if r["replayed"]]
        assert replayed and len(replayed) < len(steps)
        cells.append(f"{sum(r['bitwise_equal'] for r in replayed)}/{len(replayed)} replayed steps "
                     f"(+{len(steps) - len(replayed)} capture steps eager)")
    row = next(ln for ln in cn.p150_runs_table().splitlines() if ln.startswith("| Traced decode logits bitwise"))
    assert [c.strip() for c in row.split("|")[2:4]] == cells


M15_FP32 = REPO / "eval" / "medgemma-1.5-4b-it" / "results_fp32_cpu.json"


def test_the_medgemma_1_5_table_cites_its_own_fp32_reference_and_device_runs(cn):
    if not M15_FP32.is_file():
        pytest.skip("no MedGemma-1.5-4B fp32 reference committed")
    table = cn.m15_eval_table()
    lines = table.splitlines()
    assert lines[0].startswith("| eval, MedGemma-1.5-4B | split |")
    files = {f for _, f, _ in cn.sources}
    assert "eval/medgemma-1.5-4b-it/results_fp32_cpu.json" in files
    for p in ("fast", "accurate"):
        ran = (REPO / cn.proot(p) / "medgemma-1.5-4b-it" / "eval_full" / f"results_tt_{p}_gate.json").is_file()
        assert ran == (f"{cn.proot(p)}/medgemma-1.5-4b-it/eval_full/results_tt_{p}_gate.json" in files)
    body = [ln.split("|")[1:-1] for ln in lines[2:]]
    assert len(body) == 6 and all(len(c) == 5 and c[4].strip().isdigit() for c in body)


def test_a_skipped_device_test_is_not_counted_as_passed(cn, tmp_path, monkeypatch):
    (tmp_path / "t.xml").write_text('<testsuites><testsuite tests="4" failures="0" errors="0" skipped="2"/></testsuites>')
    monkeypatch.setattr(cn, "ROOT", tmp_path)
    assert cn._junit("t", ".") == "2/2 passed (2 skipped)"


def test_the_medgemma_1_5_runs_table_lists_the_controls_with_no_gate_to_fail(cn):
    if not (EVIDENCE / "medgemma-1.5-4b-it" / "stage_report.json").is_file():
        pytest.skip("no MedGemma-1.5-4B stage report committed")
    row = next(ln for ln in cn.m15_runs_table().splitlines() if ln.startswith("| Negative controls with no gated stage"))
    fast, accurate = (c.strip() for c in row.split("|")[2:4])
    assert fast.startswith("2 (") and "negctl_vision_chain_fast_perturbed" in fast
    assert accurate.startswith("1 (") and "negctl_decode_accurate_text_pos1" in accurate
