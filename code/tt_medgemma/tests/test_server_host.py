"""The server app on the host with a stub model (no device, no weights): routes, error codes, the OpenAI subset."""

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tt_medgemma.api import InputError, MedGemmaOutput, check_messages
from tt_medgemma.server import app as server


class Stub:
    device_info = {"backend": "stub"}
    info = {"backend": "cpu_fp32", "profile": "fast", "precision": {"name": "stub"}, "weights": {"repo": "r"},
            "max_new_tokens": 1024, "max_seq_len": 4096, "stop_token_ids": [1, 106]}

    def __init__(self, cfg):
        self.cfg, self.calls, self.closed = cfg, [], False

    def __call__(self, prompt=None, image=None, *, system=None, messages=None, max_new_tokens=None):
        if messages is not None:
            messages = check_messages(messages)
        elif not prompt:
            raise InputError("prompt: empty")
        self.calls.append(dict(prompt=prompt, image=image, system=system, messages=messages, n=max_new_tokens))
        if max_new_tokens == 999:
            raise RuntimeError("device fell over")
        if max_new_tokens == 998:
            return MedGemmaOutput("x", [1], "stop", 3, "cpu_fp32", "fast", {"generate": float("nan")})
        return MedGemmaOutput("No", [3771, 106], "stop", 5, "cpu_fp32", "fast", {"generate": 1.0})

    def close(self):
        self.closed = True


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("TT_MESH_SHAPE", "1x1")
    app = server.create_app(model_factory=Stub)
    with TestClient(app) as c:
        yield c, app.state.medgemma


def png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_routes_and_info(client):
    c, state = client
    assert c.get("/").json()["routes"][-1] == "/v1/chat/completions"
    for path in ("/health", "/v1/health"):
        h = c.get(path).json()
        assert h["status"] == "ok" and h["backend"] == "cpu_fp32" and h["profile"] == "fast"
    info = c.get("/info").json()
    assert {"model", "task", "status", "backend", "profile", "precision", "hardware", "weights", "device",
            "mesh_shape", "input", "output", "boot_ms", "source"} <= set(info)
    assert info["source"]["repo"].endswith("/medgemma-4b-p150")
    assert c.get("/v1/models").json() == {"object": "list", "data": [
        {"id": "google/medgemma-4b-it", "object": "model", "owned_by": "1c99"}]}


def test_predict_returns_model_output_and_timing(client):
    c, state = client
    r = c.post("/predict", json={"prompt": "q", "system": "s", "image": {"data": png_b64()}, "max_new_tokens": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "No" and body["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    assert {"decode", "lock_wait", "model_call", "total", "generate"} <= set(body["timing_ms"])
    call = state.model.calls[-1]
    assert call["system"] == "s" and call["n"] == 3 and call["image"].size == (8, 8)  # decoded before the lock


@pytest.mark.parametrize("req,code", [
    ({"prompt": "q", "image": {"data": "not base64!"}}, 400),
    ({"prompt": ""}, 400),
    ({"prompt": "q", "temperature": 0.5}, 422),
    ({}, 422),
    ({"prompt": "q", "max_new_tokens": 999}, 500),
    ({"prompt": "q", "max_new_tokens": 998}, 500),
])
def test_predict_errors(client, req, code):
    c, _ = client
    r = c.post("/predict", json=req)
    assert r.status_code == code, r.text


def test_chat_completions_subset(client):
    c, state = client
    r = c.post("/v1/chat/completions", json={
        "model": "google/medgemma-4b-it", "temperature": 0, "max_tokens": 4,
        "messages": [{"role": "system", "content": "s"},
                     {"role": "user", "content": [{"type": "text", "text": "q"},
                                                  {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64()}}]}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "chat.completion" and body["choices"][0]["message"] == {"role": "assistant", "content": "No"}
    assert body["choices"][0]["finish_reason"] == "stop" and body["usage"]["completion_tokens"] == 2
    msgs = state.model.calls[-1]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"] and msgs[1]["content"][1]["type"] == "image"
    assert state.model.calls[-1]["n"] == 4


@pytest.mark.parametrize("req", [
    {"messages": [{"role": "user", "content": "q"}], "temperature": 0.7},
    {"messages": [{"role": "user", "content": "q"}], "stream": True},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]},
    {"messages": [{"role": "tool", "content": "q"}]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64()}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64()}}]}]},
    {"messages": []},
    [1, 2],
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": 123}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": None}}]}]},
])
def test_chat_rejects_outside_the_subset(client, req):
    c, _ = client
    assert c.post("/v1/chat/completions", json=req).status_code == 400


def test_503_while_starting_and_close_on_shutdown(monkeypatch):
    app = server.create_app(model_factory=Stub)
    state = app.state.medgemma
    c = TestClient(app)  # no lifespan: the model never loads
    assert c.get("/health").json()["status"] == "starting"
    assert c.post("/predict", json={"prompt": "q"}).status_code == 503
    with TestClient(app):
        model = state.model
    assert model.closed and state.model is None


def test_failed_start_raises_and_multichip_is_refused(monkeypatch):
    def boom(cfg):
        raise RuntimeError("no device")

    with pytest.raises(RuntimeError, match="no device"), TestClient(server.create_app(model_factory=boom)):
        pass
    monkeypatch.setenv("TT_MESH_SHAPE", "2x2")
    with pytest.raises(RuntimeError, match="exactly one Blackhole chip"), TestClient(server.create_app(model_factory=Stub)):
        pass


def test_parse_mesh_shape():
    p = server.parse_mesh_shape
    assert p("1x1") == p("(1, 1)") == p("1,1") == p(None) == (1, 1)
    with pytest.raises(RuntimeError):
        p("one")


def test_import_reads_no_env_and_loads_no_torch():
    import subprocess
    import sys

    code = "import sys, tt_medgemma.server.app as a; assert a.app; assert 'torch' not in sys.modules, 'torch imported'"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("path,body", [
    ("/predict", {"prompt": "q", "image": {"data": base64.b64encode(b"GIF89a not an image").decode()}}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "q"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"junk").decode()}}]}]}),
])
def test_image_is_decoded_before_waiting_for_the_device_lock(client, path, body):
    import threading

    c, state = client
    got = []
    state.lock.acquire()  # another request holds the chip
    try:
        t = threading.Thread(target=lambda: got.append(c.post(path, json=body)))
        t.start()
        t.join(10)
        assert not t.is_alive(), "a bad image waited for the device lock"
    finally:
        state.lock.release()
        t.join()
    assert got[0].status_code == 400 and "PNG or JPEG" in got[0].json()["detail"]


@pytest.mark.parametrize("chunked", [False, True])
def test_body_over_the_limit_is_413_also_when_chunked(monkeypatch, chunked):
    monkeypatch.setenv("TT_MESH_SHAPE", "1x1")
    monkeypatch.setenv("MEDGEMMA_MAX_BODY_MB", "0.001")  # 1048 bytes
    body = b'{"prompt": "' + b"x" * 5000 + b'"}'
    app = server.create_app(model_factory=Stub)
    with TestClient(app) as c:
        content = (body[i:i + 1000] for i in range(0, len(body), 1000)) if chunked else body
        r = c.post("/predict", content=content, headers={"content-type": "application/json"})
        assert r.status_code == 413, r.text
        assert not app.state.medgemma.model.calls


def test_health_and_info_answer_while_every_worker_thread_waits_for_the_device(client):
    import threading

    import anyio

    c, state = client
    c.portal.call(lambda: setattr(anyio.to_thread.current_default_thread_limiter(), "total_tokens", 1))
    state.lock.acquire()  # a long generation holds the chip
    waiter = threading.Thread(target=lambda: c.post("/predict", json={"prompt": "q"}))
    try:
        waiter.start()  # takes the only worker thread, then blocks on the lock
        got = {}
        probes = [threading.Thread(target=lambda p=p: got.__setitem__(p, c.get(p).status_code))
                  for p in ("/health", "/v1/health", "/info", "/", "/v1/models")]
        for t in probes:
            t.start()
        for t in probes:
            t.join(10)
        assert got == {p: 200 for p in ("/health", "/v1/health", "/info", "/", "/v1/models")}
    finally:
        state.lock.release()
        waiter.join()
        c.portal.call(lambda: setattr(anyio.to_thread.current_default_thread_limiter(), "total_tokens", 40))


def test_smoke_test_reports_whether_every_generated_token_matches_the_reference():
    import importlib.util
    from pathlib import Path

    path = Path(server.__file__).with_name("smoke_test.py")
    spec = importlib.util.spec_from_file_location("smoke_test", path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    ref = {"token_ids": [6075, 165521, 107, 106]}
    assert smoke.compare_reference({"token_ids": [6075, 165521, 107, 106]}, ref, "tt")[0]["all_tokens_match"] is True
    assert smoke.compare_reference({"token_ids": [6075, 1, 107, 106]}, ref, "tt")[0]["all_tokens_match"] is False
    assert smoke.compare_reference({"token_ids": [6075, 165521]}, ref, "tt")[0]["all_tokens_match"] is False
    assert smoke.SAMPLE_STEMS["cxr"] == "cxr_describe"


def test_text_long_sample_asks_for_eight_tokens_and_its_reference_generates_eight_without_a_stop():
    import importlib.util
    import json
    from pathlib import Path

    path = Path(server.__file__).with_name("smoke_test.py")
    spec = importlib.util.spec_from_file_location("smoke_test", path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    stem = smoke.SAMPLE_STEMS["text_long"]
    request = json.loads((smoke.SAMPLES / f"{stem}.request.json").read_text())
    reference = json.loads((smoke.SAMPLES / f"{stem}.reference.json").read_text())
    assert "image_file" not in request and request["max_new_tokens"] >= 8
    assert len(reference["token_ids"]) == request["max_new_tokens"]
    assert reference["finish_reason"] == "length"


def test_bad_pixel_cap_fails_server_config():
    assert server.config_from_env({})["max_image_pixels"] == 40_000_000
    with pytest.raises(ValueError, match="MEDGEMMA_MAX_IMAGE_PIXELS"):
        server.config_from_env({"MEDGEMMA_MAX_IMAGE_PIXELS": "40M"})


def test_image_cap_is_the_one_info_reports(monkeypatch):
    """/info reports the cap read at startup; requests use that cap, not a later change to the environment."""
    monkeypatch.setenv("TT_MESH_SHAPE", "1x1")
    monkeypatch.setenv("MEDGEMMA_MAX_IMAGE_PIXELS", "63")
    with TestClient(server.create_app(model_factory=Stub)) as c:
        assert "at most 63 pixels" in c.get("/info").json()["input"]["image"]
        monkeypatch.setenv("MEDGEMMA_MAX_IMAGE_PIXELS", "1000")
        r = c.post("/predict", json={"prompt": "q", "image": {"data": png_b64()}})
        assert r.status_code == 400 and "over 63 pixels" in r.json()["detail"]


def test_smoke_test_sends_a_request_file_outside_the_samples_and_records_its_reference_tokens(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    path = Path(server.__file__).with_name("smoke_test.py")
    spec = importlib.util.spec_from_file_location("smoke_test", path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    req = tmp_path / "cxr_describe.request.json"
    req.write_text(json.dumps({"prompt": "Describe this X-ray", "max_new_tokens": 8}))
    a = smoke.parse_args(["--request", str(req), "--reference", str(smoke.SAMPLES / "cxr_describe.reference.json")])
    request, reference = smoke.request_and_reference(a)
    assert request == req and reference == smoke.SAMPLES / "cxr_describe.reference.json"
    a = smoke.parse_args(["--sample", "cxr"])
    assert smoke.request_and_reference(a) == (smoke.SAMPLES / "cxr_describe.request.json",
                                              smoke.SAMPLES / "cxr_describe.reference.json")
    try:
        smoke.parse_args(["--request", str(req)])
        raise AssertionError("--request without --reference must be refused")
    except SystemExit:
        pass
