"""media/demo_transcript.md is the generator's output over the committed run records."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
GEN = ROOT / "code" / "scripts" / "make_demo_transcript.py"


@pytest.mark.skipif(not GEN.is_file(), reason="not a source checkout")
def test_demo_transcript_is_regenerated_and_shows_the_cxr_mismatch():
    assert subprocess.run([sys.executable, str(GEN), "--check"]).returncode == 0, "run make_demo_transcript.py"
    text = (ROOT / "media" / "demo_transcript.md").read_text()
    assert "Tokens identical: no." in text and "first_token_match=0.0" in text
    assert text.count("Tokens identical: yes, all 8.") == 2
    assert "Left subclavian vein" in text
    assert "runs on p150; not yet run" in text
