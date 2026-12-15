"""Host-side input encoding. Delegates to the pinned upstream Gemma3Processor so CPU and TT paths share it.

Upstream contract (Gemma3ImageProcessor, checked by tests/test_host.py):
RGB, resize to 896x896 bilinear (no aspect preservation, no pan-and-scan), x/255, (x-0.5)/0.5 -> [-1, 1],
and 256 <image_soft_token> ids between <start_of_image> and <end_of_image> with token_type_ids=1 on them.
"""

import torch

IMAGE_SIZE = 896
IMAGE_TOKENS = 256


def encode(processor, messages: list[dict], pixel_dtype: torch.dtype = torch.float32):
    batch = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    if "pixel_values" in batch:
        batch["pixel_values"] = batch["pixel_values"].to(pixel_dtype)
    return batch


def stop_token_ids(processor) -> list[int]:
    """eos, and the token the pinned chat template closes a turn with (read off its own rendering)."""
    tok = processor.tokenizer
    turn = processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "x"}]}], tokenize=False)
    return [tok.eos_token_id, tok(turn.rstrip(), add_special_tokens=False).input_ids[-1]]
