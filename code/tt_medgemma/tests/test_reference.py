import json
from pathlib import Path

import pytest
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError

from tt_medgemma.host.preprocess import encode
from tt_medgemma.host.prompts import vqa_messages
from tt_medgemma.reference.model import load_reference, meta_4b
from tt_medgemma.weights import ARCH_4B, MEDGEMMA_1_5_4B_IT, MEDGEMMA_4B_IT, PARAM_COUNT_4B, STANDIN_TINY


def test_arch_4b_param_count_matches_published_total():
    assert sum(p.numel() for p in meta_4b().parameters()) == PARAM_COUNT_4B


@pytest.mark.parametrize("spec", [MEDGEMMA_4B_IT, MEDGEMMA_1_5_4B_IT], ids=lambda s: s.key)
def test_arch_4b_matches_real_config_when_access_granted(spec):
    try:
        path = hf_hub_download(spec.repo, "config.json", revision=spec.revision)
    except GatedRepoError:
        pytest.skip(f"{spec.repo} is gated for this HF account; accept terms on its model page")
    real = json.loads(Path(path).read_text())
    for section in ("text_config", "vision_config"):
        for k, v in ARCH_4B[section].items():
            if k in real[section]:
                assert real[section][k] == v, f"{section}.{k}: real={real[section][k]} ours={v}"
    # the pinned config.json spells rope the transformers-4 way; check it field by field
    text, rope = real["text_config"], ARCH_4B["text_config"]["rope_parameters"]
    assert text["rope_scaling"] == {"factor": rope["full_attention"]["factor"], "rope_type": rope["full_attention"]["rope_type"]}
    assert text["rope_theta"] == rope["full_attention"]["rope_theta"]
    assert text["rope_local_base_freq"] == rope["sliding_attention"]["rope_theta"]


@pytest.fixture(scope="module")
def standin():
    return load_reference(STANDIN_TINY, torch.float32)


def test_reference_is_bitwise_deterministic(standin, processor, sample_image):
    batch = encode(processor, vqa_messages(sample_image, "is there evidence of an aortic aneurysm?"))
    with torch.inference_mode():
        a = standin(**batch).logits
        b = load_reference(STANDIN_TINY, torch.float32)(**batch).logits
    assert a.dtype == torch.float32
    assert torch.equal(a, b), "two independent fp32 CPU loads disagree"


def test_greedy_generation_is_deterministic(standin, processor, sample_image):
    batch = encode(processor, vqa_messages(sample_image, "is there evidence of an aortic aneurysm?"))
    runs = [standin.generate(**batch, max_new_tokens=8, do_sample=False)[0].tolist() for _ in range(2)]
    assert runs[0] == runs[1]
