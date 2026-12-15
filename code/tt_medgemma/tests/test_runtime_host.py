"""tt runtime setup on the host, no device: the tt weight cache is keyed by the weights it was converted from (I6)."""

import os

import pytest

from tt_medgemma.tt import runtime
from tt_medgemma.tt.profiles import PROFILES


def snapshot(path, shard: bytes, config: bytes = b'{"model_type": "gemma3"}'):
    path.mkdir(parents=True)
    (path / "config.json").write_bytes(config)
    (path / "model-00001-of-00001.safetensors").write_bytes(shard)
    return path


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDGEMMA_TT_CACHE", str(tmp_path / "tt_cache"))
    for var in ("TT_CACHE_PATH", "HF_MODEL", "MESH_DEVICE", "MAX_PREFILL_CHUNK_SIZE"):  # set_env writes these; setenv makes monkeypatch undo it
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    return tmp_path / "tt_cache"


def cache_path(weights, tag=""):
    runtime.set_env(PROFILES["fast"], tag, weights)
    return os.environ["TT_CACHE_PATH"]


def test_other_weights_get_another_tt_cache(cache, tmp_path):
    pinned = snapshot(tmp_path / "pinned", b"\x00" * 64)
    finetune = snapshot(tmp_path / "finetune", b"\x01" * 64)
    other_config = snapshot(tmp_path / "config", b"\x00" * 64, b'{"model_type": "gemma3", "x": 1}')
    paths = {cache_path(pinned), cache_path(finetune), cache_path(other_config)}
    assert len(paths) == 3
    assert cache_path(snapshot(tmp_path / "copy", b"\x00" * 64)) == cache_path(pinned)
    assert all(p.startswith(str(cache / "fast-")) for p in paths)
    assert cache_path(pinned, "perturbed0.05") == cache_path(pinned) + "-perturbed0.05"


def test_fingerprint_is_memoised_until_a_shard_changes(cache, tmp_path, monkeypatch):
    w = snapshot(tmp_path / "w", b"\x00" * 64)
    first = cache_path(w)
    calls = []
    real = runtime._sha256_file
    monkeypatch.setattr(runtime, "_sha256_file", lambda p: calls.append(p) or real(p))
    assert cache_path(w) == first and not calls
    (w / "model-00001-of-00001.safetensors").write_bytes(b"\x02" * 65)
    assert cache_path(w) != first and len(calls) == 1


def test_every_checkpoint_gets_the_medgemma_4b_prefill_chunk_size(cache, tmp_path):
    """tt-metal's gemma3 ModelArgs gives "medgemma-4b" 128K-token prefill chunks on a P150 by model name; any other
    name ("medgemma-1.5-4b") falls back to 4K. The env value is the same 128, so both checkpoints run one setup
    (model_args_diff.py on the p150 checks it)."""
    cache_path(snapshot(tmp_path / "w", b"\x00" * 64))
    assert os.environ["MAX_PREFILL_CHUNK_SIZE"] == "128"


class FakeTTNN:
    """Records what open_mesh_device receives."""

    class DispatchCoreType:
        ETH, WORKER = "ETH", "WORKER"

    def __init__(self):
        self.opened, self.closed = [], []
        self.DispatchCoreConfig = lambda kind: ("config", kind)
        self.MeshShape = lambda r, c: (r, c)

    def open_mesh_device(self, **kw):
        self.opened.append(kw)
        return "mesh"

    def close_mesh_device(self, mesh):
        self.closed.append(mesh)


@pytest.fixture
def fake_ttnn(monkeypatch, tmp_path):
    import sys

    t = FakeTTNN()
    monkeypatch.setitem(sys.modules, "ttnn", t)
    (tmp_path / "metal/tt_metal/impl/dispatch").mkdir(parents=True)
    (tmp_path / "metal/tt_metal/impl/dispatch/topology.cpp").write_text("// stock tree, no Blackhole ETH-dispatch patch\n")
    monkeypatch.setenv("TT_METAL_HOME", str(tmp_path / "metal"))
    monkeypatch.delenv("TT_DISPATCH_CORE_TYPE", raising=False)
    return t


def opened_dispatch(t):
    return t.opened[-1].get("dispatch_core_config")


def test_default_dispatch_is_eth_as_every_recorded_run(fake_ttnn):
    with runtime.open_mesh():
        pass
    assert opened_dispatch(fake_ttnn) == ("config", "ETH") and fake_ttnn.closed == ["mesh"]


def test_worker_dispatch_opens_without_eth_config(fake_ttnn, monkeypatch):
    monkeypatch.setenv("TT_DISPATCH_CORE_TYPE", "worker")
    with runtime.open_mesh():
        pass
    assert opened_dispatch(fake_ttnn) is None


def test_auto_falls_back_to_worker_without_the_eth_patch(fake_ttnn, monkeypatch, tmp_path):
    monkeypatch.setenv("TT_DISPATCH_CORE_TYPE", "auto")
    with pytest.warns(RuntimeWarning, match="ETH-dispatch patch"):
        assert runtime.resolve_dispatch() == "worker"
    (tmp_path / "metal/tt_metal/impl/dispatch/topology.cpp").write_text("single_chip_arch_1cq_no_dispatch_s\n")
    assert runtime.resolve_dispatch() == "eth"


def test_unknown_dispatch_names_the_variable(fake_ttnn, monkeypatch):
    monkeypatch.setenv("TT_DISPATCH_CORE_TYPE", "ethernet")
    with pytest.raises(ValueError, match="TT_DISPATCH_CORE_TYPE"):
        runtime.resolve_dispatch()


def test_accurate_caps_the_prefill_sdpa_chunks(monkeypatch):
    """tt_transformers picks 256-row SDPA chunks from 2048 rows; with accurate's fp32 SDPA accumulation and bf16 KV
    the image-masked prefill needs 1680512 B of circular buffers per core, over the 1572864 B of L1
    (eval/sim/runs/i9_sdpa_l1_red.txt). fast keeps tt_transformers' choice."""
    import sys
    import types

    class Cfg:
        def __init__(self, compute_with_storage_grid_size, exp_approx_mode, q_chunk_size, k_chunk_size):
            self.compute_with_storage_grid_size, self.q_chunk_size, self.k_chunk_size = (
                compute_with_storage_grid_size, q_chunk_size, k_chunk_size)

    monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace(SDPAProgramConfig=Cfg))

    def upstream(seq_len, chunk_start_idx=None):
        c = 256 if seq_len >= 2048 else 64
        return Cfg((12, 10), False, c, c)

    for name, want in (("accurate", (128, 64)), ("fast", (256, 64))):
        args = types.SimpleNamespace(get_attn_sdpa_prefill_program_config=upstream)
        runtime.cap_sdpa_prefill_chunks(args, PROFILES[name])
        got = [args.get_attn_sdpa_prefill_program_config(s, None) for s in (2048, 1024)]
        assert tuple(c.q_chunk_size for c in got) == want and tuple(c.k_chunk_size for c in got) == want, name


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_decode_sdpa_runs_without_accumulation_as_gemma3_requires(name):
    # gemma3 ModelArgs._force_sdpa_decode_hifi2_na: single-device decode SDPA needs HiFi2 without fp32 or packer
    # accumulation. accurate's HiFi4 + fp32 acc with the bf16 KV cache stopped both accurate decode runs at step 1
    # with a static-CB / L1 clash (eval/sim/runs/decode_accurate_*.log).
    assert dict(PROFILES[name].decoder_ops)["SDPA_DECODE"] == "HIFI2_NA"


def test_accurate_pins_the_decode_sdpa_k_chunk():
    """Without a k_chunk the decode SDPA op takes the largest power-of-2 divisor of the cache length, at most 512.
    512 bf16 KV rows per chunk clash with L1 at the first accurate decode step on ttsim, under HiFi4 and HiFi2-NA alike
    (eval/sim/runs/decode_smoke_accurate.red_k512.log). accurate uses gemma3's fixed-chunk hook at its default 256,
    whose bf16 chunk is smaller than fast's 512-row bfloat8_b one; fast keeps the op's choice."""
    import types

    for name, want in (("accurate", (True, 256)), ("fast", (False, None))):
        args = types.SimpleNamespace()
        runtime.pin_sdpa_decode_chunk(args, PROFILES[name])
        got = (getattr(args, "force_fixed_decode_k_chunk", False), getattr(args, "_gemma3_sdpa_decode_k_chunk_override", None))
        assert got == want, name


def test_fast_vision_keeps_bfloat8_b_weights_and_runs_its_matmuls_at_hifi4(monkeypatch):
    """At HiFi2 the fast vision matmuls put the whole forward from pixels under its frozen gate on the p150;
    HiFi4 clears it with the weights still bfloat8_b. Both gemma3 vision config slots must carry the HiFi4 kernel."""
    import types

    fast = PROFILES["fast"]
    assert fast.vision_weight_dtype == "bfloat8_b"
    assert (fast.vision_matmul.fidelity, fast.vision_matmul.fp32_acc) == ("HiFi4", True)
    monkeypatch.setattr(runtime, "kernel_config", lambda mesh, k: k)
    v = runtime.vision_args(types.SimpleNamespace(), "mesh", fast)
    assert v.compute_kernel_config_hifi4 == v.compute_kernel_config_hifi2 == fast.vision_matmul
