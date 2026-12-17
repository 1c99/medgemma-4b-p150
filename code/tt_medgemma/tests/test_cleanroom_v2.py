"""The clean-room v2 adapter (code/scripts/cleanroom_v2_port.py): every row has a pre-registered v2 type, and the rows
are the N=100 answer-agreement gates of both checkpoints."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code" / "scripts"))
port = pytest.importorskip("cleanroom_v2_port")


def test_every_gate_row_has_a_v2_type():
    for split in port.SPLITS:
        for metric in port.METRICS[split]:
            assert port.gates_v2.metric_type(metric) == "agreement"


@pytest.mark.parametrize("gates,suffix", [(HERE / "test_e2e_device.gates.json", ""),
                                          (HERE / "medgemma-1.5-4b-it" / "test_e2e_device.gates.json", "-1.5")])
def test_the_rows_are_the_n100_gates(gates, suffix):
    frozen = {k for k, v in json.loads(gates.read_text())["gates"].items() if v.get("n") == 100}
    rows = {f"{p}:{s.removesuffix(suffix)}.{m}" for p in port.PROFILES for s in port.SPLITS
            if s.endswith(suffix) and (suffix or "-" not in s) for m in port.METRICS[s]}
    assert rows == frozen


def test_bf16_col_major_rhs_keeps_the_dtype_and_values_and_restores_matmul():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    a = torch.randn(2, 3, 40, 24, generator=g).bfloat16()
    b = torch.randn(2, 3, 24, 16, generator=g).bfloat16()
    want = (a.float() @ b.float())
    orig = torch.matmul
    with port.bf16_col_major_rhs():
        got = torch.matmul(a, b)
        f32 = torch.matmul(a.float(), b.float())
    assert torch.matmul is orig
    assert got.dtype == torch.bfloat16 and got.shape == want.shape
    assert torch.allclose(got.float(), want, rtol=1e-2, atol=1e-2)
    assert torch.equal(f32, a.float() @ b.float())
