"""The tt backend's decode loop, host only. TTSession.generate prefills the prompt once (the device fills its KV
cache) and then decodes one token per forward at the next position. Driven by the stand-in fp32 model in place of the
device (prefill fills an HF KV cache, decode feeds one token), it must reproduce HF greedy generate token for token on
an image prompt and a text prompt, and stop on a stop id. MEDGEMMA_DECODE=reprefill keeps the old loop, which re-runs
prefill on the grown prompt for every token."""

import pytest
import torch

from tt_medgemma.host.preprocess import encode, stop_token_ids
from tt_medgemma.host.prompts import medqa_messages, vqa_messages
from tt_medgemma.reference.model import load_reference
from tt_medgemma.tt.backend import TTSession
from tt_medgemma.weights import STANDIN_TINY


@pytest.fixture(scope="module")
def standin():
    return load_reference(STANDIN_TINY, torch.float32)


class StandinDevice:
    """The device contract on the stand-in: prefill(batch) fills a KV cache and returns the last-token logits;
    decode(token, pos) writes that token's K/V at `pos` and returns the logits that follow it."""

    def __init__(self, model):
        self.model, self.calls = model, []

    def prefill(self, batch):
        self.calls.append(("prefill", batch["input_ids"].shape[1]))
        out = self.model(**batch, use_cache=True)
        self.past, self.mask = out.past_key_values, batch["attention_mask"]
        return out.logits[0, -1]

    def decode(self, token, pos):
        self.calls.append(("decode", pos))
        self.mask = torch.cat([self.mask, torch.ones(1, 1, dtype=self.mask.dtype)], dim=1)
        out = self.model(input_ids=torch.tensor([[token]]), attention_mask=self.mask, past_key_values=self.past,
                         cache_position=torch.tensor([pos]), use_cache=True)
        self.past = out.past_key_values
        return out.logits[0, -1]


def session_on(model, decode_mode="kv"):
    s = TTSession.__new__(TTSession)  # no device: prefill and decode are the stand-in's
    dev = StandinDevice(model)
    s.next_token_logits, s.decode_logits, s.decode_mode = dev.prefill, dev.decode, decode_mode
    return s, dev


def batch_for(processor, sample_image, prompt):
    msgs = vqa_messages(sample_image, "is there a fracture?") if prompt == "image" else \
        medqa_messages("Q?", dict(A="a", B="b", C="c", D="d"))
    return dict(encode(processor, msgs))


@pytest.mark.parametrize("prompt", ["image", "text"])
@torch.inference_mode()
def test_generate_prefills_once_then_decodes_at_the_next_positions(standin, processor, sample_image, prompt):
    batch = batch_for(processor, sample_image, prompt)
    s = batch["input_ids"].shape[1]
    want = standin.generate(**batch, max_new_tokens=6, do_sample=False, eos_token_id=[-1])[0, s:]
    session, dev = session_on(standin)
    assert session.generate(batch, 6, set()) == want.tolist()
    assert dev.calls == [("prefill", s)] + [("decode", s + i) for i in range(5)]


@pytest.mark.parametrize("prompt", ["image", "text"])
@torch.inference_mode()
def test_reprefill_mode_reruns_prefill_on_the_grown_prompt(standin, processor, sample_image, prompt):
    batch = batch_for(processor, sample_image, prompt)
    s = batch["input_ids"].shape[1]
    want = standin.generate(**batch, max_new_tokens=6, do_sample=False, eos_token_id=[-1])[0, s:]
    session, dev = session_on(standin, "reprefill")
    assert session.generate(batch, 6, set()) == want.tolist()
    assert dev.calls == [("prefill", s + i) for i in range(6)]


def test_decode_mode_comes_from_the_environment(monkeypatch):
    from tt_medgemma.tt.backend import decode_mode_default

    monkeypatch.delenv("MEDGEMMA_DECODE", raising=False)
    assert decode_mode_default() == "kv"
    monkeypatch.setenv("MEDGEMMA_DECODE", "reprefill")
    assert decode_mode_default() == "reprefill"
    monkeypatch.setenv("MEDGEMMA_DECODE", "paged")
    with pytest.raises(ValueError, match="MEDGEMMA_DECODE"):
        decode_mode_default()


@torch.inference_mode()
def test_generate_stops_on_stop_id(standin, processor, sample_image):
    batch = dict(encode(processor, vqa_messages(sample_image, "is there a fracture?")))
    first = int(standin(**batch).logits[0, -1].argmax())
    session, dev = session_on(standin)
    assert session.generate(batch, 6, {first} | set(stop_token_ids(processor))) == [first]
    assert [c[0] for c in dev.calls] == ["prefill"]


def test_pinned_vision_features_are_reused_and_other_pixels_refused():
    px, feats = torch.randn(1, 3, 896, 896), torch.randn(1, 256, 8)
    s = TTSession.__new__(TTSession)
    s._image, s._pinned = (px, feats), True
    assert s.image_features(px.clone()) is feats
    assert s.image_features(px + 2 / 255) is feats  # VM resize rounding, one uint8 level
    with pytest.raises(ValueError, match="other pixel_values"):
        s.image_features(px + 3 / 255)


class FakeDecoder:
    def __init__(self, logits, decode_logits=None):
        self.logits, self.decode_logits = logits, decode_logits

    def embed(self, ids):
        return torch.zeros(1, ids.shape[1], 8)

    def prefill(self, emb, attn_masks=None):
        return self.logits

    def decode(self, token, pos):
        return self.decode_logits


@pytest.mark.parametrize("logits,why", [
    (torch.full((262208,), float("nan")), "not finite"),
    (torch.tensor([0.0, float("inf"), 1.0]), "not finite"),
    (torch.zeros(262208), "constant"),
])
def test_dead_device_logits_raise_instead_of_answering(logits, why):
    from tt_medgemma.tt.backend import DeviceOutputError

    s = TTSession.__new__(TTSession)
    s.decoder = FakeDecoder(logits)
    with pytest.raises(DeviceOutputError, match=f"decoder logits.*{why}"):
        s.generate({"input_ids": torch.tensor([[2, 3, 4]]), "attention_mask": torch.ones(1, 3)}, 4, set())


def test_dead_decode_step_logits_raise_instead_of_answering():
    from tt_medgemma.tt.backend import DeviceOutputError

    s = TTSession.__new__(TTSession)
    s.decoder = FakeDecoder(torch.arange(10.0), decode_logits=torch.full((10,), float("nan")))
    with pytest.raises(DeviceOutputError, match="decode logits.*not finite"):
        s.generate({"input_ids": torch.tensor([[2, 3, 4]]), "attention_mask": torch.ones(1, 3)}, 4, set())


def test_non_finite_image_features_raise(monkeypatch):
    import sys
    import types

    from tt_medgemma.tt.backend import DeviceOutputError

    monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace(to_torch=lambda t: t))
    s = TTSession.__new__(TTSession)
    s._pinned, s._image = False, None
    s._vision = types.SimpleNamespace(forward=lambda px: torch.full((1, 256, 8), float("nan")))
    with pytest.raises(DeviceOutputError, match="image features"):
        s.image_features(torch.zeros(1, 3, 896, 896))


def test_server_answers_500_naming_the_dead_output(processor):
    from fastapi.testclient import TestClient

    from tt_medgemma.api import MedGemma
    from tt_medgemma.server import app as server

    s = TTSession.__new__(TTSession)
    s.decoder = FakeDecoder(torch.full((262208,), float("nan")))
    model = MedGemma(processor=processor, backend="tt", profile="fast", weights={"repo": "r", "revision": "v"},
                     runner=s.generate, close=None, device={})
    with TestClient(server.create_app(model_factory=lambda cfg: model)) as c:
        r = c.post("/predict", json={"prompt": "q", "max_new_tokens": 2})
    assert r.status_code == 500 and "decoder logits" in r.json()["detail"]
