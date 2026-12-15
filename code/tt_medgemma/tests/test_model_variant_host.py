import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tt_medgemma.api import MedGemma
from tt_medgemma.server.app import config_from_env
from tt_medgemma.weights import MEDGEMMA_1_5_4B_IT, MEDGEMMA_4B_IT, MODEL_ENV, active, per_model

CODE = Path(__file__).resolve().parents[2]
TESTS = CODE / "tt_medgemma" / "tests"

PATHS = """
import json
from tt_medgemma.tt import compare, gates, runtime
print(json.dumps({"weights": str(runtime.WEIGHTS), "goldens": str(compare.GOLDENS), "tensors": str(compare.TENSORS),
                  "pcc": str(gates.GATES), "decode": str(gates.DECODE_GATES), "chain": str(gates.VISION_CHAIN_GATES)}))
"""


def paths_under(model: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in (MODEL_ENV, "TT_MEDGEMMA_GOLDENS", "TT_MEDGEMMA_DATA")}
    env |= {"PYTHONPATH": str(CODE), "TT_MEDGEMMA_DATA": "/data"} | ({MODEL_ENV: model} if model else {})
    out = subprocess.run([sys.executable, "-c", PATHS], env=env, check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def test_default_is_medgemma_4b(monkeypatch):
    monkeypatch.delenv(MODEL_ENV, raising=False)
    assert active() is MEDGEMMA_4B_IT


def test_unknown_model_is_refused(monkeypatch):
    monkeypatch.setenv(MODEL_ENV, "standin-tiny")
    with pytest.raises(ValueError, match="expected one of"):
        active()


def test_4b_keeps_its_shipped_paths():
    p = paths_under(None)
    assert p["weights"] == "/data/weights/models--google--medgemma-4b-it/snapshots/290cda5eeccbee130f987c4ad74a59ae6f196408"
    assert p["goldens"] == str(TESTS / "goldens" / "medgemma-4b-it")
    assert p["tensors"] == "/data/goldens/medgemma-4b-it"
    assert p["pcc"] == str(TESTS / "test_pcc_device.gates.json")
    assert p["decode"] == str(TESTS / "test_decode_device.gates.json")
    assert p["chain"] == str(TESTS / "test_vision_chain_device.gates.json")


def test_1_5_gets_its_own_weights_goldens_and_gates():
    p = paths_under("medgemma-1.5-4b-it")
    assert p["weights"] == ("/data/weights/models--google--medgemma-1.5-4b-it/snapshots/"
                            "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b")
    assert p["goldens"] == str(TESTS / "goldens" / "medgemma-1.5-4b-it")
    assert p["tensors"] == "/data/goldens/medgemma-1.5-4b-it"
    for k, name in (("pcc", "test_pcc_device"), ("decode", "test_decode_device"), ("chain", "test_vision_chain_device")):
        assert p[k] == str(TESTS / "medgemma-1.5-4b-it" / f"{name}.gates.json")


def test_per_model_never_moves_a_4b_file():
    f = Path("eval/results_fp32_cpu.json")
    assert per_model(f, MEDGEMMA_4B_IT) == f
    assert per_model(f, MEDGEMMA_1_5_4B_IT) == Path("eval/medgemma-1.5-4b-it/results_fp32_cpu.json")


def test_resolve_weights_pins_the_revision_of_the_requested_repo(tmp_path, monkeypatch):
    monkeypatch.delenv("MEDGEMMA_WEIGHTS_DIR", raising=False)
    (tmp_path / "config.json").write_text("{}")
    _, w = MedGemma.resolve_weights("google/medgemma-1.5-4b-it", weights_dir=tmp_path)
    assert w["revision"] == MEDGEMMA_1_5_4B_IT.revision
    _, w = MedGemma.resolve_weights(weights_dir=tmp_path)
    assert (w["repo"], w["revision"]) == (MEDGEMMA_4B_IT.repo, MEDGEMMA_4B_IT.revision)
    monkeypatch.setenv(MODEL_ENV, MEDGEMMA_1_5_4B_IT.key)
    _, w = MedGemma.resolve_weights(weights_dir=tmp_path)
    assert (w["repo"], w["revision"]) == (MEDGEMMA_1_5_4B_IT.repo, MEDGEMMA_1_5_4B_IT.revision)


def test_server_serves_the_selected_checkpoint_unless_hf_model_is_set():
    assert config_from_env({})["model_id"] == MEDGEMMA_4B_IT.repo
    assert config_from_env({MODEL_ENV: MEDGEMMA_1_5_4B_IT.key})["model_id"] == MEDGEMMA_1_5_4B_IT.repo
    assert config_from_env({MODEL_ENV: MEDGEMMA_1_5_4B_IT.key, "HF_MODEL": "x/y"})["model_id"] == "x/y"


FREEZE_PATHS = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("fz", sys.argv[1])
fz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fz)
print(json.dumps({"gates": str(fz.GATES), "fp32": fz.FP32, "n100": fz.N100_SOURCE, "sources": sorted(fz.SOURCES)}))
"""


def freeze_paths_under(model: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != MODEL_ENV} | {"PYTHONPATH": str(CODE)}
    env |= {MODEL_ENV: model} if model else {}
    script = CODE / "scripts" / "freeze_e2e_gates.py"
    out = subprocess.run([sys.executable, "-c", FREEZE_PATHS, str(script)], env=env, check=True, capture_output=True,
                         text=True).stdout
    return json.loads(out)


def test_freeze_e2e_gates_keeps_the_4b_paths():
    p = freeze_paths_under(None)
    assert p["gates"] == str(TESTS / "test_e2e_device.gates.json")
    assert p["fp32"] == "eval/results_fp32_cpu.json"
    assert p["n100"] == "packaging/evidence/p150/eval_full/results_tt_{profile}_{split}.json"
    assert "gate.answer_agreement" in p["sources"]


def test_freeze_e2e_gates_freezes_1_5_from_its_own_p150_runs_only():
    p = freeze_paths_under(MEDGEMMA_1_5_4B_IT.key)
    assert p["gates"] == str(TESTS / "medgemma-1.5-4b-it" / "test_e2e_device.gates.json")
    assert p["fp32"] == "eval/medgemma-1.5-4b-it/results_fp32_cpu.json"
    assert p["n100"] == "packaging/evidence/p150/medgemma-1.5-4b-it/eval_full/results_tt_{profile}_{split}.json"
    assert p["sources"] == []


M15_EVIDENCE = CODE.parent / "packaging" / "evidence" / "p150" / MEDGEMMA_1_5_4B_IT.key
needs_m15_evidence = pytest.mark.skipif(not M15_EVIDENCE.is_dir(), reason="the p150 runs live in the source repo only")

M15_N100 = """
import json, sys
from tt_medgemma.tests import test_e2e_device as e2e
fails = {}
for p in ("fast", "accurate"):
    for s in ("gate", "heldout"):
        tt = json.load(open(f"{sys.argv[1]}/eval_full/results_tt_{p}_{s}.json"))
        fails[f"{p}/{s}"] = e2e.n100_failures(tt, e2e.fp32_reference(), s, p)
        for item in tt["splits"][s]["medqa"]["items"][:20]:
            item["pred"] = "flipped"
        fails[f"{p}/{s}/flipped"] = e2e.n100_failures(tt, e2e.fp32_reference(), s, p)
print(json.dumps(fails))
"""


def under_m15(*args) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != MODEL_ENV} | {"PYTHONPATH": str(CODE), MODEL_ENV: MEDGEMMA_1_5_4B_IT.key}
    return subprocess.run([sys.executable, *args], env=env, cwd=CODE.parent, capture_output=True, text=True)


@needs_m15_evidence
def test_1_5_recorded_runs_meet_its_frozen_stage_gates_and_its_controls_fail_them():
    r = under_m15("-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not device",
                  str(TESTS / "test_pcc_device.py"))
    assert r.returncode == 0, r.stdout[-2000:]


@needs_m15_evidence
def test_1_5_full_split_runs_meet_its_n100_gates_and_flipped_answers_fail_them():
    r = under_m15("-c", M15_N100, str(M15_EVIDENCE))
    assert r.returncode == 0, r.stderr[-2000:]
    fails = json.loads(r.stdout.splitlines()[-1])
    for key, f in fails.items():
        assert (f == []) != key.endswith("/flipped"), (key, f)
