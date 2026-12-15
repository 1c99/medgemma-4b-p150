"""fp32 CPU golden reference: upstream HF Gemma3ForConditionalGeneration at a pinned revision."""

import os

import torch
from transformers import AutoProcessor, Gemma3Config, Gemma3ForConditionalGeneration

from tt_medgemma.weights import ARCH_4B, WeightsSpec

DTYPES = {"cpu_fp32": torch.float32, "cpu_bf16": torch.bfloat16}


def set_deterministic(threads: int | None = None) -> None:
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    if threads:
        torch.set_num_threads(threads)


def load_processor(spec: WeightsSpec):
    return AutoProcessor.from_pretrained(spec.repo, revision=spec.revision)


def load_reference(spec: WeightsSpec, dtype: torch.dtype = torch.float32, attn: str = "eager"):
    """Eager attention is the golden: it is the plain-math path a TTNN port is compared against."""
    set_deterministic(int(os.environ.get("TT_MEDGEMMA_THREADS", "0")) or None)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        spec.repo, revision=spec.revision, dtype=dtype, attn_implementation=attn
    )
    return model.eval().to("cpu")


def arch_4b_config(attn: str = "eager") -> Gemma3Config:
    cfg = Gemma3Config(**ARCH_4B)
    cfg._attn_implementation = attn
    return cfg


def random_4b(dtype: torch.dtype = torch.float32, attn: str = "eager"):
    """Full-size 4B with seeded random init. Valid for shape, op and throughput work, never accuracy."""
    torch.manual_seed(0)
    return Gemma3ForConditionalGeneration(arch_4b_config(attn)).to(dtype).eval()


def meta_4b(attn: str = "eager"):
    """Full-size 4B on the meta device: real shapes, no memory. Used by op_inventory."""
    with torch.device("meta"):
        return Gemma3ForConditionalGeneration(arch_4b_config(attn)).eval()
