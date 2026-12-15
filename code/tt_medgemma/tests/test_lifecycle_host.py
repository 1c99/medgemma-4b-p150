"""Device lifecycle on the host with fakes: a tt start that fails after the mesh opened closes the mesh (N-I6)."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from tt_medgemma import api
from tt_medgemma.tt import backend, decoder, overlay, runtime


@pytest.fixture
def mesh(monkeypatch):
    state = {"open": 0}

    class Mesh:
        def compute_with_storage_grid_size(self):
            return type("Grid", (), {"x": 12, "y": 10})()

    @contextmanager
    def open_mesh(dispatch=None):
        state["open"] += 1
        try:
            yield Mesh()
        finally:
            state["open"] -= 1

    monkeypatch.setattr(overlay, "install", lambda: None)
    monkeypatch.setattr(runtime, "check_tt_metal_pin", lambda: "fake")
    monkeypatch.setattr(runtime, "open_mesh", open_mesh)
    return state


class Boom(RuntimeError):
    pass


def boom(*_a, **_k):
    raise Boom("fails after the mesh opened")


@pytest.mark.parametrize("step", ["make_args", "TextDecoder"])
def test_session_init_failure_closes_the_mesh(mesh, monkeypatch, step):
    class Args:
        def load_state_dict(self):
            return {}

    monkeypatch.setattr(runtime, "make_args", boom if step == "make_args" else lambda *a, **k: Args())
    monkeypatch.setattr(decoder, "TextDecoder", boom)
    with pytest.raises(Boom):
        backend.TTSession("fast")
    assert mesh["open"] == 0


def test_from_pretrained_closes_the_session_when_warmup_fails(processor, monkeypatch, tmp_path):
    closed = []

    class Session:
        dispatch, grid = "eth", (12, 10)
        decoder = SimpleNamespace(trace_enabled=True)

        def __init__(self, profile, weights_dir=None):
            pass

        def generate(self, batch, n, stops):
            raise Boom("warm-up failed on device")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(api.MedGemma, "resolve_weights",
                        classmethod(lambda cls, *a: (Path(tmp_path), {"repo": "r", "revision": "v"})))
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda path: processor)
    monkeypatch.setattr(backend, "TTSession", Session)
    with pytest.raises(Boom):
        api.MedGemma.from_pretrained(backend="tt", warmup=True)
    assert closed == [True]


def test_device_info_reports_the_dispatch_grid_and_decode_trace_the_session_opened(processor, monkeypatch, tmp_path):
    class Session:
        dispatch, grid = "worker", (11, 10)
        decoder = SimpleNamespace(trace_enabled=False)

        def __init__(self, profile, weights_dir=None):
            pass

        def generate(self, batch, n, stops):
            return [1]

        def close(self):
            pass

    monkeypatch.setattr(api.MedGemma, "resolve_weights",
                        classmethod(lambda cls, *a: (Path(tmp_path), {"repo": "r", "revision": "v"})))
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda path: processor)
    monkeypatch.setattr(backend, "TTSession", Session)
    m = api.MedGemma.from_pretrained(backend="tt", warmup=False)
    assert m.device_info["dispatch"] == "worker" and m.device_info["grid"] == "11x10"
    assert m.device_info["decode_trace"] is False


def test_info_reports_the_decode_trace_the_decoder_has_now(processor, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from tt_medgemma.server import app as server

    class Session:
        dispatch, grid = "worker", (11, 10)
        decoder = SimpleNamespace(trace_enabled=True)

        def __init__(self, profile, weights_dir=None):
            pass

        def generate(self, batch, n, stops):
            return [1]

        def close(self):
            pass

    monkeypatch.setattr(api.MedGemma, "resolve_weights",
                        classmethod(lambda cls, *a: (Path(tmp_path), {"repo": "r", "revision": "v"})))
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda path: processor)
    monkeypatch.setattr(backend, "TTSession", Session)
    m = api.MedGemma.from_pretrained(backend="tt", warmup=False)
    with TestClient(server.create_app(model_factory=lambda cfg: m)) as c:
        assert c.get("/info").json()["device"]["decode_trace"] is True
        Session.decoder.trace_enabled = False
        assert c.get("/info").json()["device"]["decode_trace"] is False
