"""End to end on the device, tt backend against the fp32 CPU reference on the same inputs, gated by
test_e2e_device.gates.json (frozen from committed ttsim runs; never loosened).

sample.*           the production path: ``MedGemma.from_pretrained(backend="tt")`` and ``model(...)`` on the shipped
                   samples; the first generated token must equal the one in ``<sample>.reference.json`` (the cpu_fp32
                   backend's output for the same request). The frozen gate's N=2 did not run this path: the text
                   sample went through the server, and vqa_rad_test_0000 through ``eval.py --tt-vision-features``
                   with the device vision-tower output of the chained run (gates file ``note``).
gate.*, heldout.*  answer agreement with fp32 CPU on rows of the frozen VQA-RAD / MedQA splits and, for MedQA, the
                   PCC of the four option-letter logits against fp32's (the default rows' answers alone cannot tell
                   a dead device from fp32: argmax of NaN or constant logits is 'A', row 310's answer), through
                   ``code/scripts/eval.py --backend tt`` and ``--backend cpu_fp32``. The tt backend there is the same
                   TTSession the API runs; MedQA letter scoring reads next-token logits, which the API does not return.

``MEDGEMMA_E2E_N`` picks the gate set (``gate_set``), and no other N has one:

N = 1 to 3 (default 1)  the gates frozen at N 1 to 3 on ttsim (unprefixed keys): the first k rows per split of
                        ``MEDGEMMA_E2E_TASKS`` (default ``medqa``: an image item costs about 9 simulator hours), one
                        VQA-RAD token, against a fresh cpu_fp32 run of the same rows.
N = 100                 the gates frozen from the committed p150a full-split runs (``<profile>:<split>.<task>_metric``
                        keys): every row of both tasks with eval.py's defaults, as those runs were made, against the
                        committed fp32 CPU reference they were frozen against (``eval/results_fp32_cpu.json``, source
                        repo only), not a fresh 100-item fp32 run.

The gates file ``note`` records the N each gate froze at. The eval datasets come from
``code/scripts/fetch_samples.py`` (``TT_MEDGEMMA_DATA``).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tt_medgemma.weights import MEDGEMMA_4B_IT, active, per_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FP32_REFERENCE = per_model(ROOT / "eval" / "results_fp32_cpu.json")
N100_TASKS = ("medqa", "vqa_rad")
SAMPLES = HERE.parent / "samples"
SCRIPTS = HERE.parents[1] / "scripts"
GATES_FILE = per_model(HERE / "test_e2e_device.gates.json")
# A checkpoint with no frozen gates yet has none: freeze_e2e_gates.py imports this module to measure the runs it freezes
# from, and every gate lookup (GATES[key]) still fails closed.
GATES = json.loads(GATES_FILE.read_text())["gates"] if GATES_FILE.is_file() else {}
PROFILE = os.environ.get("MEDGEMMA_PROFILE", "fast")

try:
    import ttnn  # noqa: F401

    HAS_TTNN = True
except ImportError:
    HAS_TTNN = False
pytestmark = [pytest.mark.device, pytest.mark.skipif(not HAS_TTNN, reason="needs ttnn and a p150 or ttsim")]


def gate_failure(key: str, value: float) -> str | None:
    """None when value meets the frozen gate. Written as a pass test, so NaN always fails."""
    g = GATES[key]
    ok = value >= g["threshold"] if g["direction"] == "min" else value <= g["threshold"]
    return None if ok else f"{key} = {value} misses its gate {g['direction']} {g['threshold']} (frozen at {g['value_at_freeze']})"


def check_gate(key: str, value: float) -> None:
    msg = gate_failure(key, value)
    assert msg is None, msg


def answers(results: dict, split: str) -> dict:
    out = {}
    for task, block in results["splits"][split].items():
        for item in block["items"]:
            pred = item["pred"]
            if task == "vqa_rad" and item.get("kind") == "closed":
                pred = (pred or "").strip().split()[0].strip(".,").lower() if pred else pred
            out[(task, item["row"])] = pred
    return out


def answer_agreement(tt: dict, fp32: dict, split: str) -> float:
    a, b = answers(tt, split), answers(fp32, split)
    assert a.keys() == b.keys() and a, f"tt and fp32 ran different items: {sorted(a)} vs {sorted(b)}"
    return sum(a[k] == b[k] for k in a) / len(a)


def letter_logit_pcc(tt: dict, fp32: dict, split: str) -> float | None:
    """Lowest PCC, over the MedQA items, of the tt option-letter logits against fp32's (NaN for a non-finite or
    constant side). The answer alone cannot tell a dead device from fp32 on an 'A' row: argmax of NaN or constant
    logits is 'A'. None when no MedQA item ran."""
    import torch

    from tt_medgemma.tt.compare import pcc

    ref = {it["row"]: it["letter_logits"] for it in fp32["splits"][split].get("medqa", {}).get("items", [])}
    items = tt["splits"][split].get("medqa", {}).get("items", [])
    vals = [pcc(torch.tensor(it["letter_logits"]), torch.tensor(ref[it["row"]])) for it in items]
    return None if not vals else (float("nan") if any(v != v for v in vals) else min(vals))


def gate_set(n: int) -> str:
    """The gate set frozen for N rows per split and task: "n1-3" (ttsim, MedGemma-4B only) or "n100" (p150a full
    splits)."""
    if 1 <= n <= 3 and active() == MEDGEMMA_4B_IT:
        return "n1-3"
    if n == 100:
        return "n100"
    raise ValueError(f"no e2e gate set is frozen at MEDGEMMA_E2E_N={n}; use 1 to 3, or 100")


def task_agreement(tt: dict, fp32: dict, split: str, task: str) -> float:
    """Answer agreement with fp32 on one task of one split, normalised as ``answers``."""
    a = {k: v for k, v in answers(tt, split).items() if k[0] == task}
    b = {k: v for k, v in answers(fp32, split).items() if k[0] == task and k in a}
    assert a and a.keys() == b.keys(), f"{task}: tt rows {sorted(a)} not all in fp32"
    return sum(a[k] == b[k] for k in a) / len(a)


def fp32_reference() -> dict:
    assert FP32_REFERENCE.is_file(), f"the N=100 gates compare against {FP32_REFERENCE}, in the source repo only"
    return json.loads(FP32_REFERENCE.read_text())


def n100_failures(tt: dict, fp32: dict, split: str, profile: str) -> list[str]:
    """Misses of the N=100 gates of one profile and split; a task missing from the run fails its assertion."""
    fails = [gate_failure(f"{profile}:{split}.{task}_answer_agreement", task_agreement(tt, fp32, split, task))
             for task in N100_TASKS]
    return [f for f in fails if f]


def split_failures(tt: dict, fp32: dict, split: str) -> list[str]:
    fails = [gate_failure(f"{split}.answer_agreement", answer_agreement(tt, fp32, split))]
    p = letter_logit_pcc(tt, fp32, split)
    if p is not None:
        fails.append(gate_failure(f"{split}.letter_logit_pcc", p))
    return [f for f in fails if f]


def no_sample_gate_reason(spec) -> str:
    """Why the sample tests skip for a checkpoint with no sample gate, naming only the device gates it does have."""
    if per_model(HERE / "test_decode_device.gates.json", spec).is_file():
        return f"{spec.key} has no sample gate; its decode-step gates check top-1 at every step"
    return (f"{spec.key} has no sample gate and no decode-step gate; its decode is checked by the MEDGEMMA_E2E_N=100 "
            "answer-agreement gates and the traced-decode bitwise check")


SAMPLE_STEMS = os.environ.get("MEDGEMMA_E2E_SAMPLES", "text_question,vqa_rad_test_0000").split(",")

# The samples run in a child process. On a p150 a process keeps /dev/tenstorrent after close_mesh_device until it
# exits, so a pytest process that opened the chip itself would block the eval.py children of the split tests.
SAMPLE_CHILD = """
import json, sys
from pathlib import Path
from tt_medgemma import MedGemma
samples, profile, stems = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
out = {}
with MedGemma.from_pretrained(backend="tt", profile=profile, warmup=False) as m:
    for stem in stems:
        spec = json.loads((samples / f"{stem}.request.json").read_text())
        image = samples / spec["image_file"] if spec.get("image_file") else None
        out[stem] = m(spec["prompt"], image=image, system=spec.get("system"), max_new_tokens=1).token_ids
print("SAMPLE_TOKENS " + json.dumps(out), flush=True)
"""


@pytest.fixture(scope="module")
def sample_tokens():
    """First generated token ids of the shipped samples, from one device open in a child process."""
    if "sample.first_token_match" not in GATES:
        pytest.skip(no_sample_gate_reason(active()))
    run = subprocess.run([sys.executable, "-c", SAMPLE_CHILD, str(SAMPLES), PROFILE, ",".join(SAMPLE_STEMS)],
                         check=True, stdout=subprocess.PIPE, text=True)
    line = next(ln for ln in run.stdout.splitlines() if ln.startswith("SAMPLE_TOKENS "))
    return json.loads(line.removeprefix("SAMPLE_TOKENS "))


@pytest.mark.parametrize("stem", SAMPLE_STEMS)
def test_first_token(sample_tokens, stem):
    ref = json.loads((SAMPLES / f"{stem}.reference.json").read_text())
    check_gate("sample.first_token_match", float(sample_tokens[stem][0] == ref["token_ids"][0]))


def eval_tt(out: Path, split: str, *args: str) -> dict:
    subprocess.run([sys.executable, str(SCRIPTS / "eval.py"), "--backend", "tt", "--tt-profile", PROFILE, "--split",
                    split, *args, "--out", str(out)], check=True)
    return json.loads(out.read_text())


@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_split_answer_agreement(tmp_path, split):
    n = os.environ.get("MEDGEMMA_E2E_N", "1")
    if gate_set(int(n)) == "n100":
        tt = eval_tt(tmp_path / "tt.json", split, "--tasks", ",".join(N100_TASKS), "--limit", n)
        failures = n100_failures(tt, fp32_reference(), split, PROFILE)
        assert not failures, failures
        return
    tasks = os.environ.get("MEDGEMMA_E2E_TASKS", "medqa")
    runs = {}
    for backend in ("tt", "cpu_fp32"):
        out = tmp_path / f"{backend}.json"
        extra = ["--tt-profile", PROFILE] if backend == "tt" else []
        subprocess.run([sys.executable, str(SCRIPTS / "eval.py"), "--backend", backend, "--split", split, "--tasks", tasks,
                        "--limit", n, "--vqa-max-new-tokens", "1", *extra, "--out", str(out)], check=True)
        runs[backend] = json.loads(out.read_text())
    failures = split_failures(runs["tt"], runs["cpu_fp32"], split)
    assert not failures, failures
