"""code/scripts/image_path_harvest.py and image_path_gate.py on synthetic queue outputs (no device)."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HARVEST = ROOT / "code" / "scripts" / "image_path_harvest.py"
GATE = ROOT / "code" / "scripts" / "image_path_gate.py"

VQA = {1: ("yes", "Yes"), 2: ("no", "No"), 3: ("no", "No."), 4: ("yes", "No"), 5: ("no", "No")}
MEDQA = {10: ("A", "A"), 11: ("B", "C"), 12: ("D", "D"), 13: ("C", "C"), 14: ("B", "B")}


def fp32_file(tmp: Path) -> Path:
    vqa = [{"row": r, "gold": g, "pred": p, "kind": "closed"} for r, (g, p) in VQA.items()]
    med = [{"row": r, "gold": g, "pred": p} for r, (g, p) in MEDQA.items()]
    p = tmp / "fp32.json"
    p.write_text(json.dumps({"splits": {"gate": {"vqa_rad": {"items": vqa}, "medqa": {"items": med}}}}))
    return p


def tt_item(tmp: Path, task: str, row: int, pred: str, ids=None):
    item = {"row": row, "gold": (VQA if task == "vqa_rad" else MEDQA)[row][0], "pred": pred, "s": 100.0}
    if ids is not None:
        item["token_ids"] = ids
    out = tmp / "out" / f"eval_tt_fast_{task}_r{row}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"backend": "tt_fast", "splits": {"gate": {task: {"items": [item]}}}}))


def jobs_file(tmp: Path) -> Path:
    lines = [f"vqa_fast_r{r} - python code/scripts/eval.py --backend tt --tt-profile fast --split gate --tasks vqa_rad "
             f"--rows {r} --vqa-max-new-tokens 8 --out out/eval_tt_fast_vqa_rad_r{r}.json" for r in VQA]
    lines += [f"medqa_fast_r{r} - python code/scripts/eval.py --backend tt --tt-profile fast --split gate --tasks medqa "
              f"--rows {r} --out out/eval_tt_fast_medqa_r{r}.json" for r in MEDQA]
    lines += ["srv_acc_cxr port20301 SKIP_CHAT=1 PORT=20301 bash packaging/sim_server_smoke.sh accurate cxr 8 out/srv_acc_cxr",
              "dec_acc_vqa - rm -f out/dec.jsonl; python code/scripts/run_decode_steps.py --profile accurate "
              "--sample vqa_rad_test_0000 --out out/dec.jsonl"]
    p = tmp / "q.jobs"
    p.write_text("\n".join(lines) + "\n")
    return p


def write_server_and_decode(tmp: Path):
    (tmp / "out" / "srv_acc_cxr.smoke.json").write_text(json.dumps({
        "sample": "cxr_describe", "info": {"profile": "accurate"},
        "predict": {"text": "Okay, based", "token_ids": [19058, 236764, 9], "timing_ms": {"generate": 3.6e7}},
        "reference_token_ids": [19058, 236764, 2721],
        "reference_metrics": {"first_token_match": 1.0, "prefix_tokens": 2, "tokens": 3, "all_tokens_match": False},
        "result": "PASS"}))
    rows = [{"event": "logits", "for_stage": f"decode.step0{k}.logits" if k else "prefill.logits_last", "step": k,
             "top1_tt": 5, "top1_ref": 5 if k != 2 else 6, "top1_agree": k != 2, "top5_overlap": 5} for k in range(3)]
    rows.append({"event": "done"})
    (tmp / "out" / "dec.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def run(script: Path, *args, cwd: Path):
    return subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd, capture_output=True, text=True,
                          timeout=60)


def harvest(tmp: Path):
    r = run(HARVEST, "--jobs", jobs_file(tmp), "--fp32", fp32_file(tmp), "--root", tmp, "--out", tmp / "h.json",
            "--md", tmp / "h.md", cwd=tmp)
    assert r.returncode == 0, r.stderr
    return json.loads((tmp / "h.json").read_text())


def fill_all(tmp: Path, vqa_preds=None, med_preds=None):
    for r, (_, p) in VQA.items():
        tt_item(tmp, "vqa_rad", r, (vqa_preds or {}).get(r, p), ids=[3771, 107, 106])
    for r, (_, p) in MEDQA.items():
        tt_item(tmp, "medqa", r, (med_preds or {}).get(r, p))


def test_harvest_tables_agreement_accuracy_and_tokens(tmp_path):
    fill_all(tmp_path, vqa_preds={3: "Yes"}, med_preds={14: "A"})
    write_server_and_decode(tmp_path)
    h = harvest(tmp_path)
    v, m = h["eval"]["fast/vqa_rad"], h["eval"]["fast/medqa"]
    assert v["complete"] and v["n_done"] == 5 and v["agreement"] == 0.8
    assert v["fp32_accuracy"] == 0.8 and v["tt_accuracy"] == 0.6
    assert v["constant_control_agreement"] == 0.2  # fp32 answers yes on row 1 only
    assert m["agreement"] == 0.8 and m["fp32_accuracy"] == 0.8 and m["tt_accuracy"] == 0.6
    row3 = next(x for x in v["items"] if x["row"] == 3)
    assert row3["tt_token_ids"] == [3771, 107, 106] and row3["agree"] is False
    s = h["server"][0]
    assert s["id"] == "srv_acc_cxr" and s["first_token_match"] == 1.0 and s["prefix_tokens"] == 2
    assert s["tt_token_ids"] == [19058, 236764, 9] and s["fp32_token_ids"] == [19058, 236764, 2721]
    d = h["decode"][0]
    assert d["id"] == "dec_acc_vqa" and d["top1_agree"] == "2/3" and d["finished"]
    md = (tmp_path / "h.md").read_text()
    assert "| fast | vqa_rad | 5/5 | 0.800 |" in md and "srv_acc_cxr" in md


def test_harvest_marks_missing_items_incomplete(tmp_path):
    tt_item(tmp_path, "vqa_rad", 1, "Yes")
    h = harvest(tmp_path)
    assert h["eval"]["fast/vqa_rad"]["n_done"] == 1 and not h["eval"]["fast/vqa_rad"]["complete"]
    assert h["eval"]["fast/medqa"]["n_done"] == 0 and h["eval"]["fast/medqa"]["agreement"] is None
    assert h["server"][0]["status"] == "missing" and h["decode"][0]["status"] == "missing"


def gate(tmp: Path, cmd: str):
    return run(GATE, cmd, "--harvest", tmp / "h.json", "--gates", tmp / "gates.json", cwd=tmp)


def test_freeze_refuses_incomplete_results(tmp_path):
    tt_item(tmp_path, "vqa_rad", 1, "Yes")
    harvest(tmp_path)
    r = gate(tmp_path, "freeze")
    assert r.returncode == 1 and not (tmp_path / "gates.json").exists()
    assert "incomplete" in r.stdout


def test_freeze_at_first_green_then_never_rewrites(tmp_path):
    fill_all(tmp_path)
    harvest(tmp_path)
    r = gate(tmp_path, "freeze")
    assert r.returncode == 0, r.stdout
    g = json.loads((tmp_path / "gates.json").read_text())
    assert g["fast/vqa_rad"]["agreement_min"] == 1.0 and g["fast/medqa"]["agreement_min"] == 1.0
    assert g["fast/vqa_rad"]["control_agreement"] < g["fast/vqa_rad"]["agreement_min"]
    before = (tmp_path / "gates.json").read_text()
    fill_all(tmp_path, vqa_preds={1: "No"})
    harvest(tmp_path)
    gate(tmp_path, "freeze")
    assert (tmp_path / "gates.json").read_text() == before


def test_freeze_refuses_a_key_below_the_design_bar(tmp_path):
    fill_all(tmp_path, vqa_preds={1: "No"}, med_preds={10: "B"})
    harvest(tmp_path)
    r = gate(tmp_path, "freeze")
    assert r.returncode == 1 and not (tmp_path / "gates.json").exists()


def test_freeze_refuses_when_the_constant_control_passes(tmp_path):
    fill_all(tmp_path)
    h = json.loads(json.dumps(harvest(tmp_path)))
    h["eval"]["fast/medqa"]["constant_control_agreement"] = 1.0
    (tmp_path / "h.json").write_text(json.dumps(h))
    r = gate(tmp_path, "freeze")
    assert "control" in r.stdout
    assert "fast/medqa" not in json.loads((tmp_path / "gates.json").read_text())


def test_check_fails_a_run_worse_than_the_frozen_gates(tmp_path):
    fill_all(tmp_path)
    harvest(tmp_path)
    assert gate(tmp_path, "freeze").returncode == 0
    assert gate(tmp_path, "check").returncode == 0
    fill_all(tmp_path, vqa_preds={1: "No"})
    harvest(tmp_path)
    r = gate(tmp_path, "check")
    assert r.returncode == 1 and "fast/vqa_rad" in r.stdout


def test_check_with_no_gates_fails(tmp_path):
    fill_all(tmp_path)
    harvest(tmp_path)
    assert gate(tmp_path, "check").returncode == 1


def test_unparseable_vqa_answers_never_agree_and_are_reported(tmp_path, monkeypatch):
    monkeypatch.setitem(VQA, 6, ("no", "Normal"))
    fill_all(tmp_path, vqa_preds={6: "Abnormal"})
    write_server_and_decode(tmp_path)
    v = harvest(tmp_path)["eval"]["fast/vqa_rad"]
    row6 = next(x for x in v["items"] if x["row"] == 6)
    assert row6["fp32_answer"] is None and row6["tt_answer"] is None
    assert row6["agree"] is False and row6["tt_correct"] is False and row6["fp32_correct"] is False
    assert v["agreement"] == 5 / 6
    assert v["n_unparseable_fp32"] == 1 and v["n_unparseable_tt"] == 1 and v["unparseable_rows"] == [6]
    assert "| 1/1 |" in (tmp_path / "h.md").read_text()
