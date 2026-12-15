"""speed_table.py without a device: row registry, records, the render, the cache-defeating image pair and the served
part against a local stand-in server."""

import importlib.util
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def st():
    spec = importlib.util.spec_from_file_location("medgemma_speed_table", REPO / "code" / "scripts" / "speed_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def line_of(st, table, row):
    return next(ln for ln in table.splitlines() if st.ROWS[row].label in ln)


def test_every_row_without_a_record_renders_as_not_yet_run(st):
    table = st.render([], "fast")
    for row in st.ROWS.values():
        assert row.label in table
    assert table.count(st.NOT_RUN) == len(st.ROWS)


def test_rows_cover_vision_prefill_decode_ttft_python_and_served(st):
    assert {"vision_device", "prefill_image_device", "prefill_text_device", "decode_step_device", "ttft_python",
            "python_call", "served_predict"} <= set(st.ROWS)


def test_unknown_row_or_place_is_refused(st):
    with pytest.raises(ValueError):
        st.make_record("nope", where="p150", profile="fast", values_ms=[1.0])
    with pytest.raises(ValueError):
        st.make_record("vision_device", where="gpu", profile="fast", values_ms=[1.0])


def test_a_p150_row_renders_milliseconds_with_spread(st):
    rec = st.make_record("vision_device", where="p150", profile="fast", values_ms=[10.0, 12.0, 11.0])
    line = line_of(st, st.render([rec], "fast"), "vision_device")
    assert "11.0 ms" in line and "min 10.0" in line and "max 12.0" in line and "n=3" in line and "p150" in line


def test_the_decode_row_also_renders_tokens_per_second(st):
    rec = st.make_record("decode_step_device", where="p150", profile="fast", values_ms=[20.0, 25.0, 30.0])
    line = line_of(st, st.render([rec], "fast"), "decode_step_device")
    assert "25.0 ms" in line and "40.0 tok/s" in line


def test_a_traced_decode_row_says_so_and_untraced_rows_say_untraced(st):
    traced = st.make_record("decode_step_device", where="p150", profile="fast", values_ms=[15.0], traced=True)
    eager = st.make_record("decode_step_untraced_device", where="p150", profile="fast", values_ms=[30.0])
    table = st.render([traced, eager], "fast")
    assert "decode traced, p150" in line_of(st, table, "decode_step_device")
    assert "untraced, p150" in line_of(st, table, "decode_step_untraced_device")


def test_a_ttsim_row_is_never_a_speed(st):
    rec = st.make_record("prefill_text_device", where="ttsim", profile="fast", values_ms=[5_000_000.0])
    line = line_of(st, st.render([rec], "fast"), "prefill_text_device")
    assert "not a speed" in line and " ms" not in line


def test_render_takes_the_latest_record_of_its_profile_only(st):
    old = st.make_record("vision_device", where="p150", profile="fast", values_ms=[50.0])
    new = st.make_record("vision_device", where="p150", profile="fast", values_ms=[40.0])
    other = st.make_record("vision_device", where="p150", profile="accurate", values_ms=[90.0])
    line = line_of(st, st.render([old, new, other], "fast"), "vision_device")
    assert "40.0 ms" in line and "50.0" not in line and "90.0" not in line


def test_the_image_pair_differs_in_pixels_and_not_in_size(st):
    """Each timed call alternates two images so the session's same-pixels feature cache never skips the tower."""
    from PIL import Image

    a, b = st.image_pair(REPO / "code" / "tt_medgemma" / "samples" / "vqa_rad_test_0000.png")
    ia, ib = Image.open(io.BytesIO(a)), Image.open(io.BytesIO(b))
    assert ia.size == ib.size and ia.tobytes() != ib.tobytes()


class _Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"backend": "tt", "profile": "fast", "device": {"simulator": False, "dispatch": "worker"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.bodies.append(body)
        self._send({"token_ids": [1, 2], "timing_ms": {"model_call": 3.0}})


def test_served_part_times_warm_requests_that_alternate_images(st):
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    srv.bodies = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        rec = st.served_part(f"http://127.0.0.1:{srv.server_port}", profile="fast", iters=4, max_new_tokens=8)
    finally:
        srv.shutdown()
    assert rec["row"] == "served_predict" and rec["where"] == "p150" and rec["ms"]["n"] == 4
    assert len(srv.bodies) == 5  # one warm-up
    images = [b["image"]["data"] for b in srv.bodies]
    assert all(images[i] != images[i + 1] for i in range(len(images) - 1))
    assert rec["server_timing_ms"]["model_call"]["p50"] == 3.0 and rec["new_tokens"] == [2, 2, 2, 2]


class _TraceOff(_Fake):
    """Reports the decode trace on until the first request, off after it (a capture that failed mid-run)."""

    def do_GET(self):
        self._send({"backend": "tt", "profile": "fast",
                    "device": {"simulator": False, "dispatch": "worker", "decode_trace": not self.server.bodies}})


def test_served_part_reads_the_decode_trace_after_the_requests(st):
    srv = HTTPServer(("127.0.0.1", 0), _TraceOff)
    srv.bodies = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        rec = st.served_part(f"http://127.0.0.1:{srv.server_port}", profile="fast", iters=2, max_new_tokens=8)
    finally:
        srv.shutdown()
    assert rec["traced"] is False and rec["server_device"]["decode_trace"] is False


def test_every_record_carries_the_host_load_it_ran_under(st):
    """Untraced rows include host dispatch time, so a busy shared host shows up in them; the record keeps the load."""
    rec = st.make_record("vision_device", where="p150", profile="fast", values_ms=[1.0])
    assert len(rec["host_loadavg"]) == 3 and all(x >= 0 for x in rec["host_loadavg"])


class _Model:
    """Stand-in for MedGemma.from_pretrained: a session whose decoder turns its trace off at a traced call when
    `fail` is set, as a failed capture does."""

    def __init__(self, fail):
        self.decoder, self.fail = SimpleNamespace(trace_enabled=True), fail
        self._runner = self.run

    def run(self):
        pass

    @property
    def device_info(self):
        return {"decode_trace": self.decoder.trace_enabled}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __call__(self, prompt, image=None, system=None, max_new_tokens=8):
        if self.fail and self.decoder.trace_enabled:
            self.decoder.trace_enabled = False
        return SimpleNamespace(token_ids=[1, 2], timing_ms={"generate": 1.0}, prompt_tokens=5)


@pytest.mark.parametrize("fail", [False, True])
def test_python_part_traced_rows_need_the_trace_still_on(st, monkeypatch, fail):
    import tt_medgemma

    monkeypatch.setattr(tt_medgemma.MedGemma, "from_pretrained", classmethod(lambda cls, **k: _Model(fail)))
    if fail:
        with pytest.raises(RuntimeError, match="decode trace"):
            st.python_part(profile="fast", iters=2, where="p150")
        return
    recs = st.python_part(profile="fast", iters=2, where="p150")
    assert [r["traced"] for r in recs] == [True, True]
    assert all(r["device"]["decode_trace"] is True for r in recs)
