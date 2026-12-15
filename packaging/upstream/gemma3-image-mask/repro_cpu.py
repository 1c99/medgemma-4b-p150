"""Minimal CPU repro: HF Gemma3 lets image tokens attend to later image tokens; causal prefill (tt-metal) does not.

Needs only torch and transformers (tested with transformers 5.20.2, torch 2.14.1). No download: a tiny random-init
Gemma3 is built from a config. Prompt: 4 text, 6 image, 4 text tokens. The script reads the eager attention
probabilities, so it shows what HF attends to, not how HF builds its mask, and works across transformers versions
that honour `token_type_ids`.

With token_type_ids    : an image query puts weight on later image keys (bidirectional within the image).
Without token_type_ids : that weight is exactly 0. This is the pattern tt-metal's prefill implements for every
                         Gemma3 prompt (models/tt_transformers/tt/attention.py: SDPA is_causal=True, no mask).
If the patch file sits next to this script, its new mask builder is also checked to allow exactly what HF attends to.

    python repro_cpu.py
"""

import json
import re
from pathlib import Path

import torch
import transformers
from transformers import Gemma3Config, Gemma3ForConditionalGeneration

IMAGE_ID, N_TEXT, N_IMAGE = 5, 4, 6
PATCH = Path(__file__).with_name("0001-gemma3-bidirectional-image-prefill-mask.patch")


def tiny_gemma3():
    torch.manual_seed(0)
    cfg = Gemma3Config(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=8,
                         layer_types=["sliding_attention", "full_attention"], max_position_embeddings=64),
        vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                           image_size=28, patch_size=14),
        image_token_index=IMAGE_ID, mm_tokens_per_image=N_IMAGE,
    )
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    return Gemma3ForConditionalGeneration(cfg).eval(), cfg


def patch_mask_builder():
    text = PATCH.read_text()
    path = "models/demos/multimodal/gemma3/tt/prefill_mask.py"
    hunk = re.search(rf"^\+\+\+ b/{re.escape(path)}\n@@[^\n]*@@\n(.*?)(?=^diff --git|\Z)", text, re.M | re.S).group(1)
    ns = {}
    exec("".join(l[1:] + "\n" for l in hunk.splitlines() if l.startswith("+")), ns)
    return ns["prefill_masks"]


def run() -> dict:
    model, cfg = tiny_gemma3()
    ids = torch.tensor([[2, 10, 11, 12] + [IMAGE_ID] * N_IMAGE + [13, 14, 15, 16]])
    tti = (ids == IMAGE_ID).long()
    img = tti[0].bool()
    first, last = int(img.nonzero()[0]), int(img.nonzero()[-1])
    with torch.no_grad():
        on = model.model(input_ids=ids, token_type_ids=tti, output_attentions=True)
        off = model.model(input_ids=ids, output_attentions=True)
    full = cfg.text_config.layer_types.index("full_attention")
    later = slice(first + 1, last + 1)
    out = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "prompt": f"{N_TEXT} text, {N_IMAGE} image, {N_TEXT} text tokens",
        "attn_to_later_image_tokens": {
            "query": f"first image token (position {first}), full-attention layer, summed over heads",
            "with_token_type_ids": float(on.attentions[full][0, :, first, later].sum()),
            "without_token_type_ids": float(off.attentions[full][0, :, first, later].sum()),
        },
        "max_abs_change": {
            "image_rows": float((on.last_hidden_state - off.last_hidden_state)[0, img].abs().max()),
            "text_rows_before_image": float((on.last_hidden_state - off.last_hidden_state)[0, :first].abs().max()),
        },
    }
    if PATCH.is_file():
        glob, local = patch_mask_builder()(img, cfg.text_config.sliding_window)
        hf = {t: (on.attentions[i][0] > 0).all(0) for i, t in enumerate(cfg.text_config.layer_types)}
        out["patch_mask_equals_hf"] = bool(torch.equal(glob[0, 0] == 0, hf["full_attention"])
                                           and torch.equal(local[0, 0] == 0, hf["sliding_attention"]))
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
