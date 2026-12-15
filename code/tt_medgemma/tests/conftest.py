from pathlib import Path

import pytest
from PIL import Image

from tt_medgemma.reference.model import load_processor
from tt_medgemma.weights import STANDIN_TINY

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture(scope="session")
def processor():
    """Stand-in processor: same chat template bytes and Gemma3 tokenizer as MedGemma (see README)."""
    return load_processor(STANDIN_TINY)


@pytest.fixture(scope="session")
def sample_image():
    return Image.open(SAMPLES / "vqa_rad_test_0000.png").convert("RGB")
