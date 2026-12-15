"""The Python API on the host with the cpu_fp32 backend and the real weights (skipped without access to the gated
google/medgemma-4b-it): the shipped samples reproduce their references, /predict returns exactly model(...), and the
API's greedy tokens equal the fp32 golden capture of the same prompt."""

import base64
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tt_medgemma import MedGemma
from tt_medgemma.api import InputError
from tt_medgemma.server import app as server

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
STEMS = ("vqa_rad_test_0000", "text_question")


def request(stem):
    spec = json.loads((SAMPLES / f"{stem}.request.json").read_text())
    return spec, (SAMPLES / spec["image_file"] if spec.get("image_file") else None)


@pytest.fixture(scope="module")
def model():
    from huggingface_hub.errors import GatedRepoError

    try:
        m = MedGemma.from_pretrained(backend="cpu_fp32", warmup=False)
    except (GatedRepoError, OSError) as e:
        pytest.skip(f"google/medgemma-4b-it not accessible: {e}")
    yield m
    m.close()


@pytest.mark.parametrize("stem", STEMS)
def test_sample_reproduces_reference(model, stem):
    spec, image = request(stem)
    body = model(spec["prompt"], image=image, system=spec.get("system"), max_new_tokens=spec["max_new_tokens"]).to_dict()
    body.pop("timing_ms")
    assert body == json.loads((SAMPLES / f"{stem}.reference.json").read_text())


def test_api_greedy_equals_the_fp32_golden_capture():
    ref = json.loads((SAMPLES / "vqa_rad_test_0000.reference.json").read_text())
    golden = json.loads((SAMPLES / "vqa_rad_test_0000.medgemma-4b-it.reference.json").read_text())
    assert ref["token_ids"] == golden["greedy_token_ids"][:len(ref["token_ids"])]


@pytest.mark.parametrize("stem", STEMS)
def test_predict_is_the_python_api(model, stem):
    spec, image = request(stem)
    want = model(spec["prompt"], image=image, system=spec.get("system"), max_new_tokens=2).to_dict()
    req = {"prompt": spec["prompt"], "system": spec.get("system"), "max_new_tokens": 2}
    if image is not None:
        req["image"] = {"data": base64.b64encode(image.read_bytes()).decode()}
    app = server.create_app(model_factory=lambda cfg: model)
    with TestClient(app) as c:
        got = c.post("/predict", json=req).json()
        app.state.medgemma.model = None  # the module fixture owns the model
    assert {k: v for k, v in got.items() if k != "timing_ms"} == {k: v for k, v in want.items() if k != "timing_ms"}


def test_api_refuses_bad_inputs(model):
    _, image = request("vqa_rad_test_0000")
    two = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "image", "image": image},
                                        {"type": "text", "text": "q"}]}]
    for kwargs in (dict(messages=two), dict(prompt="q", max_new_tokens=0), dict(prompt="q", image=b"not an image"),
                   dict(prompt="")):
        with pytest.raises(InputError):
            model(**kwargs)


def test_from_pretrained_validates_before_loading():
    for kwargs in (dict(profile="medium"), dict(backend="cuda"), dict(device_id=1)):
        with pytest.raises(ValueError):
            MedGemma.from_pretrained(**kwargs)


def test_offline_weights_resolve_from_a_complete_local_hf_cache(tmp_path, monkeypatch):
    """HF_HUB_OFFLINE=1 with the pinned snapshot in HF_HUB_CACHE must not reach the Hub. On a p150 host with
    huggingface_hub 1.33.0, snapshot_download at a commit-hash revision listed the repo tree over HTTP and raised
    OfflineModeIsEnabled although the snapshot was cached (packaging/evidence/p150/logs/e2e_fast.log)."""
    import huggingface_hub
    from huggingface_hub import constants
    from huggingface_hub.errors import OfflineModeIsEnabled

    from tt_medgemma.api import MedGemma

    snap = tmp_path / "models--google--medgemma-4b-it" / "snapshots" / MedGemma.DEFAULT_REVISION
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.delenv("MEDGEMMA_WEIGHTS_DIR", raising=False)
    real = huggingface_hub.snapshot_download

    def strict(*a, **k):
        if not k.get("local_files_only"):
            raise OfflineModeIsEnabled("listed the Hub in offline mode")
        return real(*a, cache_dir=str(tmp_path), **k)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", strict)
    path, meta = MedGemma.resolve_weights()
    assert Path(path) == snap and meta["revision"] == MedGemma.DEFAULT_REVISION
