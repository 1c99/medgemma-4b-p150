"""MedGemma adapter of cleanroom_v2.py: the N=100 answer-agreement rows of test_e2e_device.py, for both checkpoints.

The rows are those of the p150 gate set (`<profile>:<split>.<task>_answer_agreement`, MEDGEMMA_E2E_N=100): every
VQA-RAD and MedQA row of the frozen gate and held-out splits of eval/splits.json, run with eval.py's defaults (VQA-RAD
greedy for up to 16 tokens, MedQA by the argmax of the four option-letter logits after "Final Answer: ("), and the
answers normalised as test_e2e_device.py `answers` does. Splits `gate` and `heldout` run google/medgemma-4b-it;
`gate-1.5` and `heldout-1.5` run google/medgemma-1.5-4b-it, whose gates file has the same rows.

ref_fp32 is the transformers Gemma3ForConditionalGeneration (eager attention, `load_reference`) in float32; ref_bf16 is
the same model after `model.to(torch.bfloat16)`, with the pixel values cast to bfloat16 (eval.py's `encode` with the
backend's pixel dtype); token ids are not cast. Both go through eval.py's `run_vqa_rad` and `run_medqa`, as the device
does through the same functions with the tt backend's TTSession. A reference output holds every VQA-RAD item's
generated token ids and every MedQA item's four letter logits; the letter logits make two different computations
differ in tensor_sha256 even when every answer agrees.

One kernel choice of ref_bf16: on this CPU's canonical AVX2 kernels, ATen multiplies a bfloat16 matrix by a row-major
bfloat16 right operand about 30 times slower than by a column-major one (the eager attention's `weights @ values`, about
6 minutes per image in the vision tower). `bf16_col_major_rhs` hands torch.matmul that operand column-major: the same
bfloat16 values in, a bfloat16 product out, with float32 accumulation in another order, so about 3 in 10,000 outputs
move by one bfloat16 step. ref_fp32 runs unchanged.
"""

from __future__ import annotations

import gc
import importlib
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache

import torch

from tt_medgemma._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)
from tt_medgemma.weights import MEDGEMMA_1_5_4B_IT, MEDGEMMA_4B_IT, MODEL_ENV, WeightsSpec

PORT = "medgemma-4b-p150"
BF16_KERNEL_NOTE = ("ref_bf16: torch.matmul is given a row-major bfloat16 right operand column-major "
                    "(bf16_col_major_rhs), the fast AVX2 kernel; values and dtypes are unchanged")
PROFILES = ("accurate", "fast")
MODEL_OF = {"gate": MEDGEMMA_4B_IT, "heldout": MEDGEMMA_4B_IT,
            "gate-1.5": MEDGEMMA_1_5_4B_IT, "heldout-1.5": MEDGEMMA_1_5_4B_IT}
SPLITS = tuple(MODEL_OF)
TASKS = ("medqa", "vqa_rad")
METRICS = {s: tuple(f"{t}_answer_agreement" for t in TASKS) for s in SPLITS}
VQA_MAX_NEW_TOKENS = 16  # eval.py's default, with which the N=100 gates were frozen


@dataclass(frozen=True)
class Split:
    name: str
    spec: WeightsSpec
    rows: dict[str, tuple[int, ...]]  # task -> dataset rows

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f"{t}:{r}" for t in TASKS for r in self.rows[t])

    def describe(self) -> dict:
        return {"model": f"{self.spec.repo}@{self.spec.revision}", "split": self.name.split("-")[0],
                "vqa_max_new_tokens": VQA_MAX_NEW_TOKENS, "medqa_mode": "letter", "bf16_kernels": BF16_KERNEL_NOTE,
                **{f"{t}_rows": list(self.rows[t]) for t in TASKS}}


@contextmanager
def bf16_col_major_rhs():
    """Within the block, torch.matmul multiplies by a row-major bfloat16 right operand through a column-major copy."""
    orig = torch.matmul

    def matmul(a, b, *args, **kwargs):
        if (isinstance(b, torch.Tensor) and b.dtype == torch.bfloat16 and a.dtype == torch.bfloat16 and b.dim() >= 2
                and a.dim() >= 2 and b.stride(-1) == 1 and b.size(-1) > 1):
            b = b.transpose(-1, -2).contiguous().transpose(-1, -2)
        return orig(a, b, *args, **kwargs)
    torch.matmul = matmul
    try:
        yield
    finally:
        torch.matmul = orig


def _eval():
    return importlib.import_module("eval")


@lru_cache(maxsize=None)
def _processor(key: str):
    from tt_medgemma.reference.model import load_processor
    from tt_medgemma.weights import SPECS

    return load_processor(SPECS[key])


@lru_cache(maxsize=None)
def load_split(split: str) -> Split:
    splits = _eval().load_splits()
    base = split.split("-")[0]
    return Split(split, MODEL_OF[split], {t: tuple(splits[t][base]) for t in TASKS})


def _run(backend, s: Split) -> dict[str, torch.Tensor]:
    ev, proc = _eval(), _processor(s.spec.key)
    _, vqa = ev.run_vqa_rad(backend, proc, list(s.rows["vqa_rad"]), VQA_MAX_NEW_TOKENS)
    _, medqa = ev.run_medqa(backend, proc, list(s.rows["medqa"]), "letter", 0)
    out = {f"vqa_rad.{it['row']:05d}.tokens": torch.tensor(it["token_ids"], dtype=torch.float32) for it in vqa}
    out |= {f"medqa.{it['row']:05d}.letter_logits": torch.tensor(it["letter_logits"], dtype=torch.float32)
            for it in medqa}
    return out


def reference(dtype: torch.dtype):
    from tt_medgemma.host.preprocess import stop_token_ids
    from tt_medgemma.reference.model import load_reference

    ev = _eval()
    loaded: dict[str, object] = {}

    def backend_for(spec: WeightsSpec):
        if spec.key not in loaded:
            loaded.clear()
            gc.collect()
            model = load_reference(spec, torch.float32)
            if dtype == torch.bfloat16:
                model.to(torch.bfloat16)
            loaded[spec.key] = model
        model, proc = loaded[spec.key], _processor(spec.key)
        stops = stop_token_ids(proc)

        @torch.inference_mode()
        def generate(batch, max_new_tokens):
            out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=stops,
                                 pad_token_id=proc.tokenizer.pad_token_id)
            return out[0, batch["input_ids"].shape[1]:].tolist()

        @torch.inference_mode()
        def next_token_logits(batch):
            return model(**batch).logits[0, -1].float()

        return ev.Backend(f"cpu_{'fp32' if dtype == torch.float32 else 'bf16'}", generate, next_token_logits, dtype)

    def run(s: Split) -> dict[str, torch.Tensor]:
        if dtype != torch.bfloat16:
            return _run(backend_for(s.spec), s)
        with bf16_col_major_rhs():
            return _run(backend_for(s.spec), s)
    return run


@contextmanager
def device(profile: str):
    """Each split runs in a child process that opens the card for its checkpoint and exits: the runtime binds the
    weights to MEDGEMMA_MODEL at import (one checkpoint per process), and a process keeps the card until it exits."""
    import subprocess
    import sys
    import tempfile

    from safetensors.torch import load_file

    def run(s: Split) -> dict[str, torch.Tensor]:
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.safetensors")
            subprocess.run([sys.executable, __file__, profile, s.name, out], check=True,
                           env={**os.environ, MODEL_ENV: s.spec.key})
            return load_file(out)
    yield run


def _device_child(profile: str, split: str, out: str) -> None:
    from safetensors.torch import save_file

    from tt_medgemma.host.preprocess import stop_token_ids
    from tt_medgemma.tt.backend import TTSession
    from tt_medgemma.weights import active

    s = load_split(split)
    assert active() == s.spec, f"MEDGEMMA_MODEL is {active().key}, the {split} split runs {s.spec.key}"
    session, stops = TTSession(profile), set(stop_token_ids(_processor(s.spec.key)))
    try:
        backend = _eval().Backend(f"tt_{profile}", lambda batch, n: session.generate(batch, n, stops),
                                  session.next_token_logits, torch.float32)
        save_file({k: v.contiguous() for k, v in _run(backend, s).items()}, out)
    finally:
        session.close()


@lru_cache(maxsize=None)
def _closed(row: int) -> bool:
    from tt_medgemma.host import postprocess as post

    return bool(post.is_closed(_eval().vqa_rad_rows().iloc[row]["answer"]))


def _answers(out: dict, s: Split) -> dict[tuple[str, int], str]:
    """test_e2e_device.py `answers`: the MedQA letter, and the VQA-RAD text (a closed item's first word, lowercased)."""
    from tt_medgemma.host import postprocess as post

    ev, proc = _eval(), _processor(s.spec.key)
    got = {}
    for row in s.rows["medqa"]:
        got[("medqa", row)] = ev.MEDQA_LETTERS[int(out[f"medqa.{row:05d}.letter_logits"].argmax())]
    for row in s.rows["vqa_rad"]:
        pred = post.decode(proc, out[f"vqa_rad.{row:05d}.tokens"].long().tolist())
        if _closed(row):
            pred = ((pred or "").split() or [""])[0].strip(".,").lower() if pred else pred
        got[("vqa_rad", row)] = pred
    return got


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    a, b = _answers(out, s), _answers(ref, s)
    return {f"{t}_answer_agreement": sum(a[k] == b[k] for k in a if k[0] == t) / len(s.rows[t]) for t in TASKS}


if __name__ == "__main__":
    import sys

    _device_child(*sys.argv[1:4])
