import numpy as np
import pytest
import torch
from PIL import Image

from tt_medgemma.host import postprocess as post
from tt_medgemma.host.preprocess import IMAGE_SIZE, IMAGE_TOKENS, encode, stop_token_ids
from tt_medgemma.host.prompts import IMAGE_SYSTEM, medqa_messages, vqa_messages


def oracle_pixels(image: Image.Image) -> torch.Tensor:
    x = np.asarray(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), dtype=np.float32)
    x = (x / 255.0 - 0.5) / 0.5
    return torch.from_numpy(x).permute(2, 0, 1)[None]


def test_pixels_match_documented_contract(processor, sample_image):
    batch = encode(processor, vqa_messages(sample_image, "is there a fracture?"))
    px = batch["pixel_values"]
    assert px.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE) and px.dtype == torch.float32
    assert torch.allclose(px, oracle_pixels(sample_image), atol=1e-6), "resize/rescale/normalize drifted from the documented contract"


def test_image_token_layout(processor, sample_image):
    tok = processor.tokenizer
    batch = encode(processor, vqa_messages(sample_image, "is there a fracture?"))
    ids = batch["input_ids"][0].tolist()
    soft = tok.convert_tokens_to_ids("<image_soft_token>")
    boi, eoi = tok.convert_tokens_to_ids("<start_of_image>"), tok.convert_tokens_to_ids("<end_of_image>")
    assert ids.count(soft) == IMAGE_TOKENS
    first = ids.index(soft)
    assert ids[first - 1] == boi and ids[first + IMAGE_TOKENS] == eoi
    assert batch["token_type_ids"][0].tolist() == [int(i == soft) for i in ids]


def test_chat_template_rendering(processor):
    """Prompts go through the pinned template: system text first, then the user text, then the generation prompt."""
    msgs = medqa_messages("Q?", dict(A="a", B="b", C="c", D="d"))
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    closed = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    assert text.startswith(closed) and len(text) > len(closed), "add_generation_prompt appends the model turn"
    assert text.startswith(processor.tokenizer.bos_token)
    assert text.index("You are a helpful medical assistant.") < text.index("Answer the given question.")
    assert "(A) a (B) b (C) c (D) d" in text
    img_text = processor.apply_chat_template(vqa_messages(Image.new("RGB", (8, 8)), "q"), tokenize=False, add_generation_prompt=True)
    assert img_text.index(IMAGE_SYSTEM) < img_text.index(processor.boi_token)


def test_stop_tokens(processor):
    assert stop_token_ids(processor) == [1, 106]


@pytest.mark.parametrize("text,letter", [
    ("Reasoning...\nFinal Answer: (C)", "C"),
    ("Final Answer: B", "B"),
    ("The final answer is (D)", "D"),
    ("**Final Answer:** (A)", "A"),
    ("I think it is B", None),
    ("", None),
])
def test_medqa_extract(text, letter):
    assert post.extract_medqa_answer(text) == letter


def test_vqa_scoring():
    assert post.normalize_answer("The Left  Lung.") == "left lung"
    assert post.exact_match("Left lung.", "left lung") == 1.0
    assert post.token_f1("left upper lobe", "left lobe") == pytest.approx(0.8)
    assert post.token_f1("right", "left") == 0.0
    assert post.closed_prediction("Yes, there is.") == "yes"
    assert post.closed_prediction("There is no evidence") is None
    assert post.is_closed("No") and not post.is_closed("not seen here")


def test_standin_processor_encodes_like_medgemma(processor, sample_image):
    from huggingface_hub.errors import GatedRepoError

    from tt_medgemma.reference.model import load_processor
    from tt_medgemma.weights import MEDGEMMA_4B_IT

    try:
        real = load_processor(MEDGEMMA_4B_IT)
    except (GatedRepoError, OSError):
        pytest.skip("google/medgemma-4b-it not accessible with this HF token")
    for messages in (vqa_messages(sample_image, "is there a fracture?"), medqa_messages("Q?", dict(A="a", B="b", C="c", D="d"))):
        ours, theirs = encode(processor, messages), encode(real, messages)
        assert ours.keys() == theirs.keys()
        assert all(torch.equal(ours[k], theirs[k]) for k in ours), "stand-in processor no longer matches MedGemma's"
