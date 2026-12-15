"""The Python API's input handling on the host, with the stand-in processor (same chat template and tokenizer as
MedGemma) and a stub runner in place of a backend: image decoding, chat message order, and the response's weights."""

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from tt_medgemma.api import InputError, MedGemma, check_messages, load_image
from tt_medgemma.host.preprocess import encode


def png(mode="RGB", size=(16, 16), fmt="PNG", array=None) -> bytes:
    buf = io.BytesIO()
    (Image.fromarray(array) if array is not None else Image.new(mode, size)).save(buf, format=fmt)
    return buf.getvalue()


def png16(colour_type: int, channels: int) -> bytes:
    """A 2x2 16-bit PNG built by hand: Pillow opens 16-bit RGB and RGBA as 8-bit RGB/RGBA and cannot save them."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"".join(b"\0" + b"\x12\x34" * channels * 2 for _ in range(2))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 16, colour_type, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.fixture
def stub(processor):
    def make(weights=None):
        return MedGemma(processor=processor, backend="tt", profile="fast",
                        weights=weights or {"repo": "google/medgemma-4b-it", "revision": "290cda5e"},
                        runner=lambda batch, n, stops: [1], close=None, device={})
    return make


def test_response_reports_the_weights_actually_served(stub):
    m = stub({"repo": "me/medgemma-ft", "revision": "abc123", "local_dir": "/w"})
    assert m("q", max_new_tokens=1).to_dict()["weights"] == "me/medgemma-ft@abc123"


@pytest.mark.parametrize("image", [
    png(array=(np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 16)),  # 12-bit ramp saved as I;16 PNG
    np.zeros((8, 8, 3), dtype=np.uint16),
    np.zeros((8, 8, 3), dtype=np.float32),
    Image.new("I", (8, 8)),
    Image.new("F", (8, 8)),
    pytest.param(png16(2, 3), id="png16_rgb"),
    pytest.param(png16(6, 4), id="png16_rgba"),
])
def test_images_deeper_than_8_bit_are_refused(image):
    with pytest.raises(InputError, match="8-bit"):
        load_image(image)


def test_a_16_bit_png_file_path_is_refused(tmp_path):
    path = tmp_path / "rgb16.png"
    path.write_bytes(png16(2, 3))
    with pytest.raises(InputError, match="8-bit"):
        load_image(path)


@pytest.mark.parametrize("fmt", ["BMP", "TIFF", "GIF", "WEBP"])
def test_only_png_and_jpeg_bytes_are_decoded(fmt):
    with pytest.raises(InputError, match="PNG or JPEG"):
        load_image(png(fmt=fmt))


def test_png_and_jpeg_and_8_bit_modes_decode():
    for data in (png(), png(fmt="JPEG"), png("L"), png("RGBA"), png("P"), png("1")):
        assert load_image(data).mode == "RGB"
    assert load_image(np.zeros((8, 8, 3), dtype=np.uint8)).size == (8, 8)


def test_pixel_cap_and_decompression_bomb_are_input_errors(monkeypatch):
    monkeypatch.setenv("MEDGEMMA_MAX_IMAGE_PIXELS", "255")
    with pytest.raises(InputError, match="pixels"):
        load_image(png(size=(16, 16)))
    monkeypatch.delenv("MEDGEMMA_MAX_IMAGE_PIXELS")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)  # PIL raises DecompressionBombError above 2x this
    with pytest.raises(InputError):
        load_image(png(size=(16, 16)))


def test_truncated_image_is_an_input_error():
    with pytest.raises(InputError):
        load_image(png(array=np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8))[:400])


def text(role, t):
    return {"role": role, "content": t}


@pytest.mark.parametrize("msgs", [
    [text("user", "a"), text("user", "b")],
    [text("assistant", "a"), text("user", "b")],
    [text("user", "a"), text("system", "s"), text("user", "b")],
    [{"role": "system", "content": [{"type": "image", "image": png()}]}, text("user", "b")],
])
def test_chat_order_the_template_cannot_render_is_an_input_error(msgs):
    with pytest.raises(InputError):
        check_messages(msgs)


@pytest.mark.parametrize("msgs", [
    [None],
    ["user"],
    [{"role": "user", "content": [None]}],
    [{"role": "user", "content": ["text"]}],
    [{"role": "user", "content": 5}],
    [{"role": "user", "content": {"type": "text", "text": "q"}}],
    "user",
    None,
])
def test_malformed_messages_are_an_input_error(msgs):
    with pytest.raises(InputError):
        check_messages(msgs)


def test_valid_chat_orders_render(processor):
    for msgs in ([text("user", "a")], [text("system", "s"), text("user", "a")],
                 [text("system", "s"), text("user", "a"), text("assistant", "b"), text("user", "c")]):
        encode(processor, check_messages(msgs))


def test_every_system_text_part_reaches_the_prompt(processor):
    msgs = [{"role": "system", "content": [{"type": "text", "text": "FIRST"}, {"type": "text", "text": "SECOND"}]},
            text("user", "q")]
    rendered = processor.tokenizer.decode(encode(processor, check_messages(msgs))["input_ids"][0])
    assert "FIRST" in rendered and "SECOND" in rendered


@pytest.mark.parametrize("raw", ["40M", "0", "-5"])
def test_bad_pixel_cap_fails_at_startup(monkeypatch, raw):
    """A bad MEDGEMMA_MAX_IMAGE_PIXELS stops the model loading, instead of a 500 on every image request and on /info."""
    monkeypatch.setenv("MEDGEMMA_MAX_IMAGE_PIXELS", raw)

    def weights_not_reached(*a, **k):
        raise AssertionError("weights resolved before the pixel cap was checked")

    monkeypatch.setattr(MedGemma, "resolve_weights", weights_not_reached)
    with pytest.raises(ValueError, match="MEDGEMMA_MAX_IMAGE_PIXELS"):
        MedGemma.from_pretrained(backend="cpu_fp32")


def test_load_image_uses_the_cap_it_is_given(monkeypatch):
    """A caller that fixed its cap at startup (the server, a loaded MedGemma) passes it in; the env is not reread."""
    monkeypatch.setenv("MEDGEMMA_MAX_IMAGE_PIXELS", "1")
    assert load_image(png(size=(16, 16)), max_pixels=256).size == (16, 16)
    monkeypatch.delenv("MEDGEMMA_MAX_IMAGE_PIXELS")
    with pytest.raises(InputError, match="over 255 pixels"):
        load_image(png(size=(16, 16)), max_pixels=255)
