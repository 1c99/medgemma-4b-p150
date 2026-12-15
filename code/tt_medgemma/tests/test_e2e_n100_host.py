"""test_e2e_device picks its gate set by MEDGEMMA_E2E_N: the N 1-3 gates frozen on ttsim stay as they were, and the
N=100 gates frozen from the committed p150a full-split runs apply only at N=100."""

import copy
import json
from pathlib import Path

import pytest

from tt_medgemma.tests import test_e2e_device as e2e

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "packaging" / "evidence" / "p150" / "eval_full"
GATES = json.loads((Path(__file__).resolve().parent / "test_e2e_device.gates.json").read_text())["gates"]

SMALL_N_AS_FROZEN = {"gate.answer_agreement": (1.0, 1.0, 3), "heldout.answer_agreement": (1.0, 1.0, 1),
                     "gate.letter_logit_pcc": (0.9, 0.9318445440995466, 2),
                     "heldout.letter_logit_pcc": (0.9, 0.964182429235869, 1), "sample.first_token_match": (1.0, 1.0, 2)}
N100_AS_FROZEN = {  # (threshold, value_at_freeze): threshold = 1 - 1.5 * (1 - value), floored to 1e-5
    "fast:gate.medqa_answer_agreement": (0.88, 0.92), "fast:heldout.medqa_answer_agreement": (0.895, 0.93),
    "fast:gate.vqa_rad_answer_agreement": (0.7, 0.8), "fast:heldout.vqa_rad_answer_agreement": (0.67, 0.78),
    "accurate:gate.medqa_answer_agreement": (0.94, 0.96), "accurate:heldout.medqa_answer_agreement": (0.88, 0.92),
    "accurate:gate.vqa_rad_answer_agreement": (0.79, 0.86), "accurate:heldout.vqa_rad_answer_agreement": (0.7, 0.8),
}
needs_evidence = pytest.mark.skipif(not EVIDENCE.is_dir(), reason="the committed p150 runs live in the source repo only")


@pytest.mark.parametrize("n", [1, 2, 3])
def test_n_1_to_3_uses_the_gates_frozen_on_ttsim(n):
    assert e2e.gate_set(n) == "n1-3"


def test_n_100_uses_the_p150_gates():
    assert e2e.gate_set(100) == "n100"


@pytest.mark.parametrize("n", [0, 4, 50, 99, 101])
def test_an_n_with_no_frozen_gate_set_is_refused(n):
    with pytest.raises(ValueError, match=str(n)):
        e2e.gate_set(n)


def test_the_n_1_to_3_gates_are_unchanged():
    for key, (threshold, value, n) in SMALL_N_AS_FROZEN.items():
        g = GATES[key]
        assert (g["threshold"], g["value_at_freeze"], g["n"], g["direction"]) == (threshold, value, n, "min"), key
        assert "profile" not in g, key


def test_the_n100_gates_are_pinned():
    n100 = {k: g for k, g in GATES.items() if g.get("n") == 100}
    assert set(n100) == set(N100_AS_FROZEN)
    for key, (threshold, value) in N100_AS_FROZEN.items():
        g = n100[key]
        profile, split_metric = key.split(":")
        split = split_metric.split(".")[0]
        assert (g["threshold"], g["value_at_freeze"], g["direction"], g["profile"]) == (threshold, value, "min", profile)
        assert g["sources"] == [f"packaging/evidence/p150/eval_full/results_tt_{profile}_{split}.json"], key
        assert g["reference"] == "eval/results_fp32_cpu.json", key


@needs_evidence
@pytest.mark.parametrize("profile", ["fast", "accurate"])
@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_the_n100_gates_pass_the_committed_p150_runs(profile, split):
    tt = json.loads((EVIDENCE / f"results_tt_{profile}_{split}.json").read_text())
    assert e2e.n100_failures(tt, e2e.fp32_reference(), split, profile) == []


@needs_evidence
@pytest.mark.parametrize("task", ["medqa", "vqa_rad"])
def test_an_n100_gate_fails_when_answers_flip(task):
    tt = copy.deepcopy(json.loads((EVIDENCE / "results_tt_fast_gate.json").read_text()))
    for item in tt["splits"]["gate"][task]["items"][:20]:
        item["pred"] = "flipped"
    failures = e2e.n100_failures(tt, e2e.fp32_reference(), "gate", "fast")
    assert len(failures) == 1 and f"fast:gate.{task}_answer_agreement" in failures[0]


@needs_evidence
def test_an_n100_run_missing_a_task_fails():
    tt = json.loads((EVIDENCE / "results_tt_fast_gate.json").read_text())
    del tt["splits"]["gate"]["vqa_rad"]
    with pytest.raises(AssertionError, match="vqa_rad"):
        e2e.n100_failures(tt, e2e.fp32_reference(), "gate", "fast")


def test_the_sample_skip_names_only_the_gates_the_checkpoint_has():
    from tt_medgemma.weights import MEDGEMMA_1_5_4B_IT, per_model

    assert not per_model(e2e.HERE / "test_decode_device.gates.json", MEDGEMMA_1_5_4B_IT).is_file()
    reason = e2e.no_sample_gate_reason(MEDGEMMA_1_5_4B_IT)
    assert "decode-step gates check" not in reason
    assert "no decode-step gate" in reason and "MEDGEMMA_E2E_N=100" in reason
