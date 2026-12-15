"""Host test for patches/0001: the prefill masks tt-metal builds equal the masks HF Gemma3 attends with.

The mask builder is the new file the patch adds, extracted from the patch text itself, so this test checks the
code the overlay runs. HF's side is `create_masks_for_vision_model`, which newer transformers releases have.
"""

import importlib.util
import re
from pathlib import Path

import pytest
import torch
from transformers import Gemma3TextConfig
from transformers.models.gemma3 import modeling_gemma3 as hf

from tt_medgemma.tt.compare import golden, golden_path
from tt_medgemma.tt.overlay import PATCHES
from tt_medgemma.weights import ARCH_4B

PATCH = PATCHES / "0001-gemma3-bidirectional-image-prefill-mask.patch"

# The reference composition (sliding AND (causal OR image block)) is HF's create_masks_for_vision_model. The pinned
# transformers 5.12.1 does not have it, and its create_masks_for_generate builds a different sliding mask.
needs_hf_masks = pytest.mark.skipif(not hasattr(hf, "create_masks_for_vision_model"),
                                    reason="needs transformers with create_masks_for_vision_model (5.20.2 has it)")


def golden_or_skip(sample: str, stage: str) -> torch.Tensor:
    if not golden_path(sample, stage).is_file():
        pytest.skip("local goldens absent: run code/scripts/make_goldens.py (TT_MEDGEMMA_DATA)")
    return golden(sample, stage)
NEW_FILE = "models/demos/multimodal/gemma3/tt/prefill_mask.py"


def load_new_file_from_patch(patch: Path, path: str, tmp: Path):
    text = patch.read_text()
    hunk = re.search(rf"^\+\+\+ b/{re.escape(path)}\n@@[^\n]*@@\n(.*?)(?=^diff --git|\Z)", text, flags=re.M | re.S).group(1)
    src = "".join(line[1:] + "\n" for line in hunk.splitlines() if line.startswith("+"))
    f = tmp / Path(path).name
    f.write_text(src)
    spec = importlib.util.spec_from_file_location("prefill_mask_from_patch", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pm(tmp_path_factory):
    return load_new_file_from_patch(PATCH, NEW_FILE, tmp_path_factory.mktemp("patch"))


def hf_allowed(token_type_ids: torch.Tensor, sliding_window: int):
    cfg = Gemma3TextConfig(**{**ARCH_4B["text_config"], "sliding_window": sliding_window})
    cfg._attn_implementation = "eager"
    s = token_type_ids.shape[-1]
    masks = hf.create_masks_for_vision_model(
        config=cfg, inputs_embeds=torch.zeros(1, s, 8), attention_mask=torch.ones(1, s, dtype=torch.long),
        past_key_values=None, position_ids=torch.arange(s).view(1, -1),
        block_sequence_ids=hf.get_block_sequence_ids_for_mask(token_type_ids),
    )

    def allowed(m):
        return m[0, 0] if m.dtype == torch.bool else m[0, 0] == 0

    return allowed(masks["full_attention"]), allowed(masks["sliding_attention"])


def check(pm, token_type_ids, sliding_window):
    g, l = pm.prefill_masks(token_type_ids[0] == 1, sliding_window)
    hf_g, hf_l = hf_allowed(token_type_ids, sliding_window)
    assert torch.equal(g[0, 0] == 0, hf_g), "global-layer mask differs from HF"
    assert torch.equal(l[0, 0] == 0, hf_l), "sliding-layer mask differs from HF"
    assert set(g.unique().tolist()) <= {0.0, pm.MASKED}
    return g, l


@needs_hf_masks
@pytest.mark.parametrize("sample", ["vqa_rad_test_0000", "cxr_describe"])
def test_real_prompt_masks_match_hf(pm, sample):
    tt = golden_or_skip(sample, "input.token_type_ids")
    g, _ = check(pm, tt, sliding_window=1024)
    img = (tt[0] == 1).nonzero().flatten()
    first, last = int(img[0]), int(img[-1])
    assert g[0, 0, first, last] == 0, "first image token must see the last one (bidirectional)"
    assert g[0, 0, first - 1, first] != 0, "the text token before the image stays causal"


@needs_hf_masks
def test_two_images_and_short_window_match_hf(pm):
    tt = torch.zeros(1, 40, dtype=torch.long)
    tt[0, 3:11] = 1
    tt[0, 20:30] = 1
    g, l = check(pm, tt, sliding_window=6)
    assert g[0, 0, 3, 25] != 0, "an image must not see a later image"
    assert g[0, 0, 20, 29] == 0, "image tokens see later tokens of their own image"
    assert l[0, 0, 29, 20] != 0, "the sliding window still applies inside an image (AND after OR, as in HF)"


def test_text_only_prompt_has_no_mask(pm):
    tt = golden_or_skip("medqa_test_0000_text", "input.token_type_ids")
    assert pm.prefill_masks(tt[0] == 1, 1024) == (None, None), "text prompts keep tt-metal's causal SDPA path"


def test_overlay_loads_exactly_the_patched_files():
    from tt_medgemma.tt.overlay import LOAD_ORDER, patch_files, touched

    assert sorted({f for p in patch_files() for f in touched(p)}) == sorted(LOAD_ORDER)


def test_overlay_pre_images_match_pinned_tt_metal():
    """Every file the patches modify is the 18b718f8 blob the patch was cut against (no git metadata needed)."""
    import os
    from pathlib import Path

    from tt_medgemma.tt.overlay import check_pre_images

    if not os.environ.get("TT_METAL_HOME"):
        pytest.skip("set TT_METAL_HOME to a tt-metal tree at 18b718f8 (a models/ subset is enough)")
    check_pre_images(Path(os.environ["TT_METAL_HOME"]))


def test_published_patches_are_the_shipped_ones():
    from pathlib import Path

    from tt_medgemma.tt.overlay import patch_files

    top = Path(__file__).resolve().parents[3] / "patches"
    if not top.is_dir():
        pytest.skip("repo-root patches/ is not part of an installed package")
    assert {p.name: p.read_bytes() for p in patch_files()} == {p.name: p.read_bytes() for p in top.glob("*.patch")}
