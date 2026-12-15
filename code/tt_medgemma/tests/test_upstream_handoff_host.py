"""Host test for the patch 0001 hand-off: the patched `TtGemmaModel.prepare_inputs_prefill` builds the image masks and
`TtGemmaModel.ttnn_prefill_forward` hands them to `Transformer.ttnn_prefill_forward` (which the patch extends to pass
them to every layer).

The patched files are exported from the pinned tt-metal commit and patched in a temp dir, then executed with ttnn and
the other tt-metal imports stubbed. The device runs (check_tt.py) call TransformerBlock directly, so this is the only
check of this hand-off. Mutants that drop mask creation or forwarding must fail the same scenario.
"""

import ast
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
METAL = Path(os.environ.get("TT_METAL_PIN_ROOT") or ROOT.parents[1] / "env" / "tt-model-manager" / ".tt-metal-18b718f8")
PATCH = ROOT / "patches" / "0001-gemma3-bidirectional-image-prefill-mask.patch"
SHA = "18b718f8cc9c9f15ecec754e28489d1dc915dd81"
E2E = "models/demos/multimodal/gemma3/tt/gemma_e2e_model.py"
MASK = "models/demos/multimodal/gemma3/tt/prefill_mask.py"
MODEL = "models/tt_transformers/tt/model.py"
IMG, WINDOW = 7, 4

pytestmark = pytest.mark.skipif(not (METAL / ".git").exists(), reason="pinned tt-metal checkout absent")


@pytest.fixture(scope="module")
def patched(tmp_path_factory) -> Path:
    """The pinned files the hand-off touches, with patch 0001 applied."""
    d = tmp_path_factory.mktemp("metal0001")
    for path in (E2E, MODEL):
        (d / path).parent.mkdir(parents=True, exist_ok=True)
        (d / path).write_bytes(subprocess.run(["git", "-C", str(METAL), "show", f"{SHA}:{path}"], check=True,
                                              capture_output=True).stdout)
    subprocess.run(["git", "apply", *(f"--include={p}" for p in (E2E, MASK, MODEL)), str(PATCH)], cwd=d, check=True)
    return d


def stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


class Transformer:
    def ttnn_prefill_forward(self, x, *args, **kwargs):
        self.forwarded.append(kwargs)


def load_e2e(src: str, mask_file: Path, monkeypatch):
    ttnn = stub("ttnn", from_torch=lambda t, **_: t, to_torch=lambda t, **_: t, unsqueeze_to_4D=lambda t: t,
                ReplicateTensorToMesh=lambda *_: None, ConcatMeshToTensor=lambda *_, **__: None, uint32="uint32",
                int32="int32", bfloat16="bf16", ROW_MAJOR_LAYOUT="rm", TILE_LAYOUT="tile", DRAM_MEMORY_CONFIG="dram")
    spec = importlib.util.spec_from_file_location("prefill_mask_0001", mask_file)
    mask = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mask)
    mods = {
        "ttnn": ttnn,
        "loguru": stub("loguru", logger=None),
        "models.common.sampling.generator": stub("g", SamplingGenerator=object),
        "models.common.utility_functions": stub("u", is_blackhole=lambda: True),
        "models.demos.multimodal.gemma3.tt.gemma_vision_model": stub("v", TtGemmaTransformerVision=object),
        "models.demos.multimodal.gemma3.tt.prefill_mask": mask,
        "models.tt_transformers.tt.common": stub("c", sample_top_p=None),
        "models.tt_transformers.tt.generator": stub("gen", Generator=object),
        "models.tt_transformers.tt.model": stub("m", Transformer=Transformer),
    }
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    e2e = types.ModuleType("gemma_e2e_model_0001")
    exec(compile(src, E2E, "exec"), e2e.__dict__)
    return e2e, mask


def model(e2e, seq: int = 64):
    m = e2e.TtGemmaModel.__new__(e2e.TtGemmaModel)
    rope = SimpleNamespace(cos_matrix_prefill=torch.zeros(1, 1, seq, 4), sin_matrix_prefill=torch.zeros(1, 1, seq, 4))
    m.args = SimpleNamespace(image_token_index=IMG, sliding_window=WINDOW, prepare_residual_tensor_prefill=lambda t: t)
    m.mesh_device, m.rope_setup, m.rope_local_setup, m.forwarded = None, rope, rope, []
    m.embd = lambda tokens: torch.zeros(1, tokens.shape[-1], 8)
    return m


def prefill(m, tokens, **kw):
    m.prepare_inputs_prefill(tokens, **kw)
    m.ttnn_prefill_forward("x", chunk_start_idx=None)
    return m.forwarded[-1]


def handoff_failures(src: str, mask_file: Path, monkeypatch) -> list[str]:
    e2e, mask = load_e2e(src, mask_file, monkeypatch)
    image_prompt = torch.tensor([[2, 5, IMG, IMG, IMG, IMG, 9, 3]])
    want = mask.prefill_masks(image_prompt[0] == IMG, WINDOW)
    bad = []
    m = model(e2e)
    got = prefill(m, image_prompt)
    if not all(k in got for k in ("attn_mask_global", "attn_mask_local")):
        bad.append("image prompt: masks not forwarded")
    elif not (torch.equal(got["attn_mask_global"], want[0]) and torch.equal(got["attn_mask_local"], want[1])):
        bad.append("image prompt: forwarded masks differ from prefill_masks")
    m.ttnn_prefill_forward("x", chunk_start_idx=None)
    if "attn_mask_global" in m.forwarded[-1]:
        bad.append("masks reused by a second prefill forward")
    if "attn_mask_global" in prefill(model(e2e), torch.tensor([[2, 5, 9, 3]])):
        bad.append("text-only prompt got masks")
    if "attn_mask_global" in prefill(model(e2e), image_prompt, chunk_page_table=torch.zeros(1, 1, dtype=torch.int32)):
        bad.append("chunked prefill got masks")
    if "attn_mask_global" in prefill(model(e2e), image_prompt.repeat(2, 1)):
        bad.append("batch-2 prefill got masks")
    return bad


def test_patched_prepare_inputs_prefill_hands_the_image_masks_to_the_layer_loop(patched, monkeypatch):
    assert handoff_failures((patched / E2E).read_text(), patched / MASK, monkeypatch) == []


@pytest.mark.parametrize("drop", [
    "self._active_prefill_attn_masks = prefill_masks_to_device(masks, self.mesh_device)",
    'kwargs["attn_mask_global"], kwargs["attn_mask_local"] = masks',
], ids=["no mask creation", "no forwarding"])
def test_handoff_check_fails_when_mask_creation_or_forwarding_is_removed(patched, monkeypatch, drop):
    src = (patched / E2E).read_text()
    assert drop in src
    mutant = src.replace(drop, "pass")
    assert handoff_failures(mutant, patched / MASK, monkeypatch)


def test_patched_transformer_passes_the_masks_from_prefill_forward_to_the_layer_call(patched):
    tree = ast.parse((patched / MODEL).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Transformer")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "ttnn_prefill_forward")
    assert {"attn_mask_global", "attn_mask_local"} <= {a.arg for a in fn.args.args}
    passed = {kw.arg for c in ast.walk(fn) if isinstance(c, ast.Call) for kw in c.keywords
              if isinstance(kw.value, ast.Name) and kw.arg == kw.value.id}
    assert {"attn_mask_global", "attn_mask_local"} <= passed
