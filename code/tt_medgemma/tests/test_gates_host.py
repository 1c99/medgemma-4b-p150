"""The e2e gates file matches the committed runs it was frozen from (source repo only: those runs do not ship)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
GATES = Path(__file__).resolve().parent / "test_e2e_device.gates.json"


def skip_unless_sources_present():
    """The runs a gate froze from ship only in the source repo: ttsim runs under eval/, and the N=100 device
    runs under packaging/evidence/p150/eval_full/."""
    gates = json.loads(GATES.read_text())["gates"]
    absent = sorted({s for g in gates.values() for s in g["sources"] if not (ROOT / s).is_file()})
    if absent:
        pytest.skip(f"{len(absent)} freeze sources live in the source repo only, e.g. {absent[0]}")


def test_e2e_gates_have_the_frozen_shape_and_pass():
    g = json.loads(GATES.read_text())
    assert g["version"] == 1 and g["gates"]
    for key, v in g["gates"].items():
        profile, _, split_metric = key.rpartition(":")
        assert split_metric.split(".")[0] in ("sample", "gate", "heldout") and profile == v.get("profile", ""), key
        assert v["direction"] == "min" and v["value_at_freeze"] >= v["threshold"], key


def test_e2e_gates_match_their_runs():
    skip_unless_sources_present()
    r = subprocess.run([sys.executable, str(ROOT / "code" / "scripts" / "freeze_e2e_gates.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("key", ["gate.answer_agreement", "fast:gate.medqa_answer_agreement"])
@pytest.mark.parametrize("field,value", [("threshold", 0.0), ("direction", "max"), ("sources", []), ("n", 99),
                                         ("metric", "other"), ("profile", "other"), ("reference", "other")])
def test_check_fails_on_any_edited_gate_field(tmp_path, monkeypatch, key, field, value):
    import importlib.util

    skip_unless_sources_present()
    spec = importlib.util.spec_from_file_location("freeze_e2e_gates", ROOT / "code" / "scripts" / "freeze_e2e_gates.py")
    fz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fz)
    g = json.loads(GATES.read_text())
    g["gates"][key][field] = value
    edited = tmp_path / "gates.json"
    edited.write_text(json.dumps(g))
    monkeypatch.setattr(fz, "GATES", edited)
    monkeypatch.setattr(sys, "argv", ["freeze_e2e_gates.py", "--check"])
    assert fz.main() == 1


def dead_device_runs(letter_logits, pred="A"):
    """A tt eval result on the default gate row (MedQA 310, fp32 'A') from a device that lost its output."""
    fp32 = json.loads((ROOT / "eval" / "results_fp32_cpu.json").read_text())
    item = next(it for it in fp32["splits"]["gate"]["medqa"]["items"] if it["row"] == 310)
    tt = {"splits": {"gate": {"medqa": {"items": [dict(item, pred=pred, letter_logits=letter_logits)]}}}}
    ref = {"splits": {"gate": {"medqa": {"items": [item]}}}}
    return tt, ref


@pytest.mark.parametrize("letter_logits", [
    [float("nan")] * 4,                       # NaN logits: argmax 0 -> 'A'
    [0.0, 0.0, 0.0, 0.0],                     # constant logits: argmax 0 -> 'A'
    [3.1, -0.4, 2.2, 3.0],                    # a finite broken net that happens to answer 'A'
])
def test_default_answer_gate_fails_on_a_dead_device(letter_logits):
    from tt_medgemma.tests import test_e2e_device as e2e

    if not (ROOT / "eval" / "sim").is_dir():
        pytest.skip("the committed runs live in the source repo only")
    tt, ref = dead_device_runs(letter_logits)
    assert e2e.answer_agreement(tt, ref, "gate") == 1.0  # the answer alone cannot tell
    assert e2e.split_failures(tt, ref, "gate")


def test_default_answer_gate_passes_the_committed_device_runs():
    from tt_medgemma.tests import test_e2e_device as e2e

    if not (ROOT / "eval" / "sim").is_dir():
        pytest.skip("the committed runs live in the source repo only")
    ref = json.loads((ROOT / "eval" / "results_fp32_cpu.json").read_text())
    for split, run in (("gate", "eval_tt_fast_medqa_gate2.json"), ("heldout", "eval_tt_fast_medqa_heldout1.json")):
        tt = json.loads((ROOT / "eval" / "sim" / run).read_text())
        rows = {it["row"] for it in tt["splits"][split]["medqa"]["items"]}
        fp32 = {"splits": {split: {"medqa": {"items": [it for it in ref["splits"][split]["medqa"]["items"]
                                                       if it["row"] in rows]}}}}
        assert e2e.split_failures(tt, fp32, split) == [], split


@pytest.mark.parametrize("pcc,nrmse", [(float("nan"), 0.01), (0.9999, float("nan")), (0.9999, 0.5), (0.5, 0.01)])
def test_stage_gate_violations_fail_closed(pcc, nrmse):
    from tt_medgemma.tt.gates import violations

    gates = {"gates": {"fast": {"teacher": {"s|decoder.layer00|all": {"pcc_min": 0.999, "nrmse_max": 0.05}}}}}
    row = {"profile": "fast", "mode": "teacher", "sample": "s", "stage": "decoder.layer00", "pcc": pcc, "nrmse": nrmse}
    assert violations([row], gates)


def load_freeze():
    import importlib.util

    spec = importlib.util.spec_from_file_location("freeze_e2e_gates", ROOT / "code" / "scripts" / "freeze_e2e_gates.py")
    fz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fz)
    return fz


def eval_run(tmp_path, item):
    p = tmp_path / "eval_tt.json"
    p.write_text(json.dumps({"splits": {"gate": {"vqa_rad": {"items": [dict({"row": 0, "pred": "No"}, **item)]}}}}))
    return p


def test_first_token_gate_compares_token_ids_not_text(tmp_path):
    if not (ROOT / "eval" / "sim").is_dir():
        pytest.skip("source repo only")
    fz = load_freeze()
    assert fz.first_token([eval_run(tmp_path, {"token_ids": [3771]})]) == (1.0, 1)
    assert fz.first_token([eval_run(tmp_path, {"token_ids": [2301]})]) == (0.0, 1)  # '▁No' also decodes to "No"
    with pytest.raises(KeyError):
        fz.first_token([eval_run(tmp_path, {})])  # a run without ids cannot back the gate


def decode_run(tmp_path, pcc=0.995, top1_agree=True, logits_events=True, name="decode_fast_s.jsonl"):
    tag = {"profile": "fast", "mode": "decode", "mask": "image", "sample": "s"}
    recs = [{"event": "built", "steps": 2} | tag]
    for k in (0, 1, 2):
        stage = f"decode.step{k:02d}.logits" if k else "prefill.logits_last"
        recs.append({"stage": stage, "pcc": pcc, "nrmse": 0.08, "rows": "all"} | tag)
        if logits_events:
            recs.append({"event": "logits", "for_stage": stage, "step": k, "top1_agree": top1_agree, "top1_ref": 7,
                         "top1_tt": 7 if top1_agree else 8} | tag)
    recs += [{"event": "greedy", "greedy_tt": [7, 7, 7], "greedy_ref": [7, 7, 7], "all_top1_agree": True} | tag,
             {"event": "done"} | tag]
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return p


def test_decode_steps_carry_the_logits_bar():
    from tt_medgemma.tt.gates import design_target

    assert design_target("fast", "decode.step03.logits", "decode") == 0.98
    assert design_target("accurate", "decode.step08.logits", "decode") == 0.99


def test_freeze_takes_a_green_decode_run_and_refuses_a_top1_miss_or_a_low_pcc(tmp_path, monkeypatch):
    from tt_medgemma.tt import gates as G

    monkeypatch.setattr(G, "GATES", tmp_path / "gates.json")
    monkeypatch.setattr(G, "DECODE_GATES", tmp_path / "decode_gates.json")
    g = G.freeze(decode_run(tmp_path))
    assert set(g["gates"]["fast"]["decode"]) == {"s|prefill.logits_last|all", "s|decode.step01.logits|all",
                                                 "s|decode.step02.logits|all"}
    for name, kw in [("top1_miss", {"top1_agree": False}), ("low_pcc", {"pcc": 0.97}), ("no_logits", {"logits_events": False})]:
        with pytest.raises(AssertionError, match="not a green run"):
            G.freeze(decode_run(tmp_path, name=f"decode_fast_{name}.jsonl", **kw))


def test_decode_gates_freeze_into_their_own_file_and_load_merges_them(tmp_path, monkeypatch):
    from tt_medgemma.tt import gates as G

    stage_gates = tmp_path / "gates.json"
    stage_gates.write_text(json.dumps({"rule": "frozen", "frozen_from": {"fast/teacher": ["x"]}, "gates": {
        "fast": {"teacher": {"s|decoder.layer00|all": {"pcc_min": 0.99, "nrmse_max": 0.1}}}}}))
    before = stage_gates.read_text()
    monkeypatch.setattr(G, "GATES", stage_gates)
    monkeypatch.setattr(G, "DECODE_GATES", tmp_path / "decode_gates.json")
    monkeypatch.setattr(G, "VISION_CHAIN_GATES", tmp_path / "vision_chain_gates.json")
    G.freeze(decode_run(tmp_path))
    assert stage_gates.read_text() == before
    assert set(json.loads((tmp_path / "decode_gates.json").read_text())["gates"]["fast"]) == {"decode"}
    merged = G.load()
    assert set(merged["gates"]["fast"]) == {"teacher", "decode"}
    assert set(merged["frozen_from"]) == {"fast/teacher", "fast/decode"}


def vision_chain_run(tmp_path, post_ln=0.993):
    stages = [("vision.embeddings", 0.99999), ("vision.layer00", 0.99996), ("vision.layer12", 0.988),
              ("vision.post_layernorm", post_ln), ("mm_projector", 0.989)]
    rows = [{"profile": "accurate", "mode": "chain", "sample": "s", "stage": s, "pcc": p, "nrmse": 0.05, "rows": "all"}
            for s, p in stages]
    p = tmp_path / "vision_chain_accurate_s.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows + [{"event": "done"}]) + "\n")
    return p


def test_chained_vision_gates_freeze_into_their_own_file_and_load_merges_per_gate(tmp_path, monkeypatch):
    """test_pcc_device.gates.json is frozen (owner decision, spec section 9); a chained vision freeze after it writes
    test_vision_chain_device.gates.json, and load() keeps both files' gates under the shared accurate/chain mode."""
    from tt_medgemma.tt import gates as G

    stage_gates = tmp_path / "gates.json"
    stage_gates.write_text(json.dumps({"rule": "frozen", "frozen_from": {"accurate/chain": ["d"]}, "gates": {
        "accurate": {"chain": {"s|decoder.layer00|all": {"pcc_min": 0.99, "nrmse_max": 0.1}}}}}))
    before = stage_gates.read_text()
    monkeypatch.setattr(G, "GATES", stage_gates)
    monkeypatch.setattr(G, "DECODE_GATES", tmp_path / "decode_gates.json")
    monkeypatch.setattr(G, "VISION_CHAIN_GATES", tmp_path / "vision_chain_gates.json")
    G.freeze(vision_chain_run(tmp_path))
    assert stage_gates.read_text() == before
    assert "s|vision.post_layernorm|all" in json.loads((tmp_path / "vision_chain_gates.json").read_text())["gates"]["accurate"]["chain"]
    merged = G.load()
    assert {"s|decoder.layer00|all", "s|vision.post_layernorm|all"} <= set(merged["gates"]["accurate"]["chain"])
    assert len(merged["frozen_from"]["accurate/chain"]) == 2
    with pytest.raises(AssertionError, match="not a green run"):
        G.freeze(vision_chain_run(tmp_path, post_ln=0.985))


def test_decode_run_tag_records_its_kv_cache_length():
    """Gate runs size the KV cache at max(1024, padded prompt) while the server uses 4096, so each run says which."""
    import argparse
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_decode_steps", ROOT / "code" / "scripts" / "run_decode_steps.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = argparse.Namespace(sample="medqa_test_0000_text", features=None, ref=None, negctl=None)
    tag = mod.run_tag(a, "fast", "18b718f8abc", max_seq_len=1024)
    assert tag["max_seq_len"] == 1024 and tag["tt_metal"] == "18b718f8" and tag["mode"] == "decode"
