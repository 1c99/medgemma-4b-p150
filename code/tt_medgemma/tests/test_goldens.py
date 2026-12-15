import hashlib
import json
from pathlib import Path

import pytest
import torch

from tt_medgemma.host.preprocess import encode
from tt_medgemma.host.prompts import vqa_messages
from tt_medgemma.reference.goldens import capture, serialize
from tt_medgemma.reference.model import load_reference
from tt_medgemma.weights import STANDIN_TINY

GOLDENS = Path(__file__).parent / "goldens"


def test_standin_goldens_reproduce_manifest(processor, sample_image):
    manifest_path = GOLDENS / STANDIN_TINY.key / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("run code/scripts/make_goldens.py --model standin-tiny first")
    recorded = json.loads(manifest_path.read_text())
    if torch.__version__.split("+")[0] != recorded["torch"]:
        pytest.skip(f"bit-exact fp32 hashes hold only for the torch that wrote them ({recorded['torch']}); "
                    f"this is {torch.__version__}")
    manifest = recorded["samples"]["vqa_rad_test_0000"]
    question = json.loads((Path(__file__).parents[1] / "samples/samples.json").read_text())["vqa_rad_test_0000.png"]["question"]
    batch = encode(processor, vqa_messages(sample_image, question))
    captured = capture(load_reference(STANDIN_TINY, torch.float32), batch)
    tensors = {f"input.{k}": v for k, v in batch.items()} | captured
    assert set(tensors) == set(manifest)
    mismatched = [n for n, t in tensors.items() if hashlib.sha256(serialize(t)).hexdigest() != manifest[n]["sha256"]]
    assert not mismatched, f"fp32 CPU reference not reproducible on this platform for: {mismatched}"
