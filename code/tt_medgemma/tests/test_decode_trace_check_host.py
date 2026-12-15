"""code/scripts/decode_trace_check.py verdict, host only: bit comparison, replayed-step counts and the exit code."""

import importlib.util
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def dtc():
    spec = importlib.util.spec_from_file_location("decode_trace_check", REPO / "code" / "scripts" / "decode_trace_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bits_equal_compares_bits_not_values(dtc):
    a = torch.tensor([0.0, 1.0, float("nan")])
    assert dtc.bits_equal(a, a.clone())
    assert not dtc.bits_equal(a, torch.tensor([-0.0, 1.0, float("nan")]))
    assert not dtc.bits_equal(a[:2], torch.tensor([0.0, 1.0000001]))


def step(replayed, equal=True, top1=(1, 1)):
    return {"replayed": replayed, "bitwise_equal": equal, "top1_untraced": top1[0], "top1_traced": top1[1]}


def test_summary_counts_replayed_steps_apart_from_capture_steps(dtc):
    s = dtc.summary([step(False), step(True), step(True), step(False), step(True)])
    assert (s["replayed_steps"], s["replayed_bitwise_equal"], s["eager_steps"]) == (3, 3, 2) and s["ok"]


def test_a_step_that_differs_in_bits_fails_even_when_top1_agrees(dtc):
    s = dtc.summary([step(False), step(True, equal=False)])
    assert s["all_top1_agree"] and not s["all_bitwise_equal"] and s["replayed_bitwise_equal"] == 0 and not s["ok"]


def test_a_top1_miss_fails(dtc):
    assert not dtc.summary([step(True, top1=(1, 2))])["ok"]


def test_a_run_with_no_replayed_step_fails(dtc):
    assert not dtc.summary([step(False), step(False)])["ok"]
