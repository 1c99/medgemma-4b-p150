"""TextDecoder logic on the host, no device."""

from tt_medgemma.tt.decoder import padded_len


def test_padded_len_meets_the_tt_transformers_prefill_reshapes():
    """tt_transformers prefill (18b718f8) needs seq_len % 128 == 0; from 512 rows the KV-fill shard (seq_len/16 rows
    on 8x8 cores) must be tile-aligned and the MLP reshapes into 512-row chunks; above 1024 the attention output
    reshapes into 1024-row chunks, above 2048 the QKV matmul into 2048-row chunks. On ttsim a 1321-token prompt
    padded to 1408 failed the KV shard (eval/sim/runs/i9_red_pad1408_teacher_fast_long_image.log) and a
    1497-token prompt padded to 1536 failed the attention-output reshape (decoder_teacher_fast_long_text.log)."""
    for s in range(1, 4097):
        p = padded_len(s)
        assert p >= s and p % 128 == 0, s
        assert p < 512 or p % 512 == 0, (s, p)
        assert p <= 1024 or p % 1024 == 0, (s, p)
        assert p <= 2048 or p % 2048 == 0, (s, p)
    assert padded_len(295) == 384 and padded_len(216) == 256  # the recorded short-prompt runs keep their padding


class FakeTTNN:
    def __init__(self):
        self.to_torch_calls = 0

    def deallocate(self, t):
        pass

    def slice(self, t, starts, ends):
        return t[tuple(slice(a, b) for a, b in zip(starts, ends))]


def fake_decoder(resident: bool, n_layers: int = 3):
    import torch

    from tt_medgemma.tt.decoder import TextDecoder

    d = TextDecoder.__new__(TextDecoder)
    d.ttnn, d.n_layers, d.resident, d._blocks, d.built, d.read_back = FakeTTNN(), n_layers, resident, {}, [], []
    d.trace_enabled, d._trace = False, None
    d.layer = lambda i: d.built.append(i) or (lambda x: x + 1)
    d.run_layer = lambda block, x, rot, masks: block(x)
    d.to_device = lambda x: x
    d.rot_mats = lambda p: None
    d.to_host = lambda t, s: d.read_back.append(t) or t
    d.final_norm = lambda x: x
    d.lm_head_last = lambda normed, last: torch.tensor([float(normed.sum())])
    return d


def test_resident_decoder_builds_each_layer_once():
    import torch

    d = fake_decoder(resident=True)
    first = d.prefill(torch.zeros(1, 5, 4))
    assert torch.equal(d.prefill(torch.zeros(1, 5, 4)), first)
    assert d.built == [0, 1, 2]
    rebuilt = fake_decoder(resident=False)
    rebuilt.prefill(torch.zeros(1, 5, 4))
    rebuilt.prefill(torch.zeros(1, 5, 4))
    assert rebuilt.built == [0, 1, 2, 0, 1, 2]


def test_prefill_reads_stages_back_only_for_a_callback():
    import torch

    d = fake_decoder(resident=True)
    d.prefill(torch.zeros(1, 5, 4))
    assert d.read_back == []
    seen = []
    d.prefill(torch.zeros(1, 5, 4), on_stage=lambda name, t: seen.append(name))
    assert seen == ["decoder.layer00", "decoder.layer01", "decoder.layer02", "decoder.final_norm", "prefill.logits_last"]


def test_residency_default_is_off_on_the_simulator(monkeypatch):
    from tt_medgemma.tt.decoder import resident_default

    monkeypatch.delenv("MEDGEMMA_RESIDENT_LAYERS", raising=False)
    monkeypatch.setenv("TT_METAL_SIMULATOR", "/sim/libttsim.so")
    assert resident_default() is False
    monkeypatch.delenv("TT_METAL_SIMULATOR")
    assert resident_default() is True
    monkeypatch.setenv("MEDGEMMA_RESIDENT_LAYERS", "0")
    assert resident_default() is False


class FakeShell:
    """tt_transformers Transformer's decode entry points (model.py:699 prepare_inputs_decode, :1029 ttnn_decode_forward)."""

    def __init__(self, vocab):
        import torch

        self.layers, self.seen, self.logits = [], [], torch.arange(float(vocab + 7))

    def prepare_inputs_decode(self, tokens, current_pos):
        return tokens, current_pos, current_pos, None

    def ttnn_decode_forward(self, tokens, current_pos, rot_mat_idxs=None):
        self.seen.append((list(self.layers), int(tokens.reshape(-1)[0]), int(current_pos[0]), int(rot_mat_idxs[0])))
        return self.logits.reshape(1, 1, 1, -1), None


def test_decode_runs_the_blocks_prefill_filled_at_the_given_position():
    """The KV cache lives in each block's attention, so decode must run the very block objects the prefill ran."""
    import types

    import torch

    d = fake_decoder(resident=True)
    d.shell, d.args = FakeShell(vocab=5), types.SimpleNamespace(vocab_size=5)
    d.ttnn.to_torch = lambda t: t
    d.prefill(torch.zeros(1, 5, 4))
    blocks = [d._blocks[i] for i in range(3)]
    logits = d.decode(token=42, pos=5)
    assert d.shell.seen == [(blocks, 42, 5, 5)]
    assert torch.equal(logits, torch.arange(5.0)) and d.built == [0, 1, 2]


class TracingTTNN(FakeTTNN):
    """ttnn's trace calls over fake device tensors (torch tensors): capture records the decode forward without running
    it, as tt-metal does, and replay reruns it on whatever the input buffers hold then."""

    def __init__(self):
        super().__init__()
        self.capturing, self.traces, self.replays, self.released, self.captured = None, {}, 0, [], 0

    def to_device(self, t, device=None):
        return t.clone()

    def copy_host_to_device_tensor(self, host, dev):
        dev.copy_(host)

    def to_torch(self, t):
        return t.clone()  # a host copy, as ttnn.to_torch makes; the trace output buffer is rewritten by each replay

    def begin_trace_capture(self, mesh, cq_id=0):
        self.capturing, self.captured = self.captured, self.captured + 1
        self.traces[self.capturing] = []
        return self.capturing

    def end_trace_capture(self, mesh, tid, cq_id=0):
        self.capturing = None

    def execute_trace(self, mesh, tid, cq_id=0, blocking=False):
        self.replays += 1
        for op in self.traces[tid]:
            op()

    def release_trace(self, mesh, tid):
        self.released.append(tid)
        del self.traces[tid]


class TracedShell:
    """Logits encode (token, position, rope index), so a replay that reads stale inputs gives other logits."""

    def __init__(self, ttnn, vocab=5):
        self.ttnn, self.vocab, self.layers, self.eager = ttnn, vocab, [], 0

    def logits_for(self, tok, pos, rot):
        import torch

        return (torch.arange(float(self.vocab + 7)) + 1000 * tok + pos + 0.5 * rot).reshape(1, 1, 1, -1)

    def prepare_decode_inputs_host(self, tokens, current_pos, page_table=None):
        import torch

        return torch.nn.functional.pad(tokens, (0, 31)), current_pos.clone(), current_pos.clone(), None

    def prepare_inputs_decode(self, tokens, current_pos):
        self.eager += 1
        return self.prepare_decode_inputs_host(tokens, current_pos)

    def ttnn_decode_forward(self, tokens, current_pos, rot_mat_idxs=None, page_table=None):
        import torch

        if self.ttnn.capturing is None:
            return self.logits_for(int(tokens[0]), int(current_pos[0]), int(rot_mat_idxs[0])), None
        out = torch.zeros(1, 1, 1, self.vocab + 7)
        self.ttnn.traces[self.ttnn.capturing].append(
            lambda: out.copy_(self.logits_for(int(tokens[0]), int(current_pos[0]), int(rot_mat_idxs[0]))))
        return out, None


class FakeMesh:
    def __init__(self):
        self.programs = 10

    def num_program_cache_entries(self):
        return self.programs


def traced_decoder():
    import types

    d = fake_decoder(resident=True)
    d.ttnn, d.mesh, d.trace_enabled = TracingTTNN(), FakeMesh(), True
    d.shell, d.args = TracedShell(d.ttnn), types.SimpleNamespace(vocab_size=5)
    return d


def test_traced_decode_gives_the_untraced_logits_at_every_position():
    """The first step runs eagerly (it compiles the decode programs and writes its own K/V) and captures; every later
    step only writes the token and position into the trace's input buffers and replays."""
    import torch

    d = traced_decoder()
    steps = [(42, 5), (7, 6), (7, 7), (3, 300)]
    got = [d.decode(tok, pos) for tok, pos in steps]
    want = [d.shell.logits_for(tok, pos, pos).reshape(-1)[:5] for tok, pos in steps]
    assert all(torch.equal(g, w) for g, w in zip(got, want))
    assert (d.shell.eager, d.ttnn.replays, len(d.ttnn.traces)) == (1, 3, 1)


def test_a_compile_after_capture_retires_the_trace_before_it_replays():
    """A program compiled after capture (a new prefill length, the vision tower) holds kernel binaries that may sit
    on the trace's freed scratch; the next decode releases the trace and captures a new one instead of replaying."""
    d = traced_decoder()
    d.decode(1, 5)
    d.decode(2, 6)
    d.mesh.programs += 4
    d.decode(3, 7)
    assert d.ttnn.released == [0] and d.shell.eager == 2 and d.ttnn.replays == 1
    d.decode(4, 8)
    assert d.ttnn.replays == 2 and list(d.ttnn.traces) == [1]


def test_release_trace_and_untraced_paths():
    d = traced_decoder()
    d.decode(1, 5)
    d.release_trace()
    d.release_trace()
    assert d.ttnn.released == [0]
    d.decode(1, 3, layers=[0, 1])  # a chain-prefix smoke decode never touches the trace
    assert d._trace is None and d.shell.eager == 2
    d.trace_enabled = False
    d.decode(1, 4)
    d.decode(1, 5)
    assert d.shell.eager == 4 and d.ttnn.replays == 0


def test_a_failed_capture_falls_back_to_untraced_decode(recwarn):
    d = traced_decoder()

    def broken(mesh, cq_id=0):
        raise RuntimeError("trace region too small")

    d.ttnn.begin_trace_capture = broken
    first = d.decode(1, 5)
    assert first.tolist() == d.shell.logits_for(1, 5, 5).reshape(-1)[:5].tolist()
    assert d.trace_enabled is False and "trace region too small" in str(recwarn.pop(RuntimeWarning).message)
    d.decode(2, 6)
    assert d.shell.eager == 2


def test_a_forward_that_fails_inside_capture_releases_the_half_captured_trace(recwarn):
    d = traced_decoder()
    d.shell.ttnn_decode_forward = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("op not traceable"))
    d._decode_eager = lambda token, pos, layers=None: d.shell.logits_for(token, pos, pos).reshape(-1)[:5]
    d.decode(1, 5)
    assert d.ttnn.released == [0] and d.ttnn.capturing is None and d.trace_enabled is False
    assert "op not traceable" in str(recwarn.pop(RuntimeWarning).message)


def test_decode_trace_default(monkeypatch):
    from tt_medgemma.tt.runtime import decode_trace_default

    monkeypatch.delenv("MEDGEMMA_DECODE_TRACE", raising=False)
    monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    assert decode_trace_default() is True
    monkeypatch.setenv("TT_METAL_SIMULATOR", "/sim/libttsim.so")
    assert decode_trace_default() is False
    monkeypatch.setenv("MEDGEMMA_DECODE_TRACE", "1")
    assert decode_trace_default() is True
    monkeypatch.delenv("TT_METAL_SIMULATOR")
    monkeypatch.setenv("MEDGEMMA_DECODE_TRACE", "0")
    assert decode_trace_default() is False


def test_decode_refuses_non_resident_layers():
    import pytest

    d = fake_decoder(resident=False)
    with pytest.raises(RuntimeError, match="resident"):
        d.decode(token=1, pos=3)


def test_decode_reference_file_overrides_the_goldens(tmp_path, monkeypatch):
    """run_decode_steps.py --ref: a sample without decode goldens (long_text) is scored against an fp32 CPU reference
    file whose keys are golden stage names; any stage the file lacks still comes from the goldens."""
    import torch

    from tt_medgemma.tt import compare

    monkeypatch.setattr(compare, "golden", lambda sample, stage: torch.full((2,), -1.0))
    ref = tmp_path / "long_text.fp32.pt"
    torch.save({"decode.greedy_tokens": torch.tensor([5, 6]), "decode.step01.logits": torch.ones(2)}, ref)
    get = compare.reference("long_text", ref)
    assert get("decode.greedy_tokens").tolist() == [5, 6]
    assert get("decode.step01.logits").tolist() == [1.0, 1.0]
    assert get("decoder.inputs_embeds").tolist() == [-1.0, -1.0]
    assert compare.reference("long_text", None)("decode.step01.logits").tolist() == [-1.0, -1.0]


def test_with_image_features_replaces_only_the_image_rows_in_order():
    """run_decode_steps --features feeds the device decoder a device vision tower's output inside the golden prompt;
    the image rows (token_type_ids == 1) take the features in order, every text row keeps the golden embedding."""
    import pytest
    import torch

    from tt_medgemma.tt import compare

    embeds = torch.arange(6 * 4, dtype=torch.float32).reshape(1, 6, 4)
    tt = torch.tensor([[0, 1, 1, 1, 0, 0]])
    feats = -torch.arange(3 * 4, dtype=torch.float32).reshape(1, 3, 4) - 1
    out = compare.with_image_features(embeds, tt, feats)
    assert torch.equal(out[0, 1:4], feats[0]) and torch.equal(out[0, [0, 4, 5]], embeds[0, [0, 4, 5]])
    assert torch.equal(embeds, torch.arange(6 * 4, dtype=torch.float32).reshape(1, 6, 4))  # input untouched
    with pytest.raises(ValueError):
        compare.with_image_features(embeds, tt, feats[:, :2])


def test_logits_event_reports_the_device_margin_of_the_reference_top1():
    """A top-1 miss needs its size: the logits event carries, for the device and the reference logits alike, the
    reference top-1's logit minus the best other token's (negative when that logits row prefers another token)."""
    import torch

    from tt_medgemma.tt import compare

    ref = torch.tensor([0.0, 5.0, 3.0, 1.0, 0.5, 0.2])
    got = torch.tensor([0.0, 4.0, 4.5, 1.0, 0.5, 0.2])
    e = compare.logits_event(ref, got)
    assert (e["top1_ref"], e["top1_tt"], e["top1_agree"]) == (1, 2, False)
    assert e["top5_ref"] == [1, 2, 3, 4, 5] and e["top5_overlap"] == 5
    assert e["ref_top1_margin_ref"] == 2.0 and e["ref_top1_margin_tt"] == -0.5
