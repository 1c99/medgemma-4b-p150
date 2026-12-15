"""code/scripts/eval.py item records on the host, with a stub backend and a one-row dataset (source repo only)."""

import importlib.util
import io
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval.py"


@pytest.fixture(scope="module")
def ev():
    if not SCRIPT.is_file():
        pytest.skip("code/scripts/eval.py lives in the source repo")
    spec = importlib.util.spec_from_file_location("medgemma_eval", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vqa_items_record_the_generated_token_ids(ev, processor, monkeypatch):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    rows = pd.DataFrame([{"image": {"bytes": buf.getvalue()}, "question": "is it?", "answer": "no"}])
    monkeypatch.setattr(ev, "vqa_rad_rows", lambda: rows)
    tok = processor.tokenizer
    no, space_no = tok.convert_tokens_to_ids("No"), tok.convert_tokens_to_ids("▁No")
    assert processor.decode([no]).strip() == processor.decode([space_no]).strip() == "No"
    backend = ev.Backend("stub", lambda batch, n: [space_no], None, torch.float32)
    _, items = ev.run_vqa_rad(backend, processor, [0], 1)
    assert items[0]["token_ids"] == [space_no]
