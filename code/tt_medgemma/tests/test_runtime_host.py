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


def test_decode_sdpa_fidelity_per_profile():
    """gemma3 ModelArgs._force_sdpa_decode_hifi2_na forces single-device decode SDPA to HiFi2 without accumulation;
    fast keeps it. On ttsim, accurate's HiFi4 + fp32 acc with the bf16 KV cache stopped at step 1 with a static-CB /
    L1 clash (eval/sim/runs/decode_accurate_*.log) before its k chunk was pinned to 256 rows. With that chunk it runs
    on the p150, eager and traced, and brings decode closer to fp32 at no measured cost
    (packaging/evidence/p150/wavefive-r7-9700x/rootcause/)."""
    assert dict(PROFILES["fast"].decoder_ops)["SDPA_DECODE"] == "HIFI2_NA"
    assert dict(PROFILES["accurate"].decoder_ops)["SDPA_DECODE"] == "HIFI4_FP32"
    assert PROFILES["accurate"].sdpa_decode_k_chunk == 256


def test_accurate_keeps_every_decoder_activation_bf16():
    """With TensorGroup.ACTIVATION unset, tt_transformers casts prefill Q to bfloat8_b before SDPA and writes the
    attention output projection, the gated MLP product and the down projection in bfloat8_b (attention.py, mlp.py
    `activation_dtype or ttnn.bfloat8_b`). accurate sets it to bf16; fast keeps tt_transformers' choice."""
    assert dict(PROFILES["accurate"].decoder_tensors)["ACTIVATION"] == "BF16"
    assert "ACTIVATION" not in dict(PROFILES["fast"].decoder_tensors)


def test_accurate_norms_lm_head_and_gelu():
    acc, fast = PROFILES["accurate"], PROFILES["fast"]
    assert (acc.decoder_norm.fidelity, acc.decoder_norm.fp32_acc) == ("HiFi4", True)
    assert (acc.lm_head.fidelity, acc.lm_head.fp32_acc) == ("HiFi4", True)
    assert acc.mlp_gelu_approx is False
    assert (fast.decoder_norm, fast.lm_head, fast.mlp_gelu_approx) == (None, None, True)


def _fake_ttnn(monkeypatch):
    import sys
    import types

    class UnaryWithParam:
        def __init__(self, op_type, *param):
            self.op_type, self.params = op_type, list(param)
    ns = types.SimpleNamespace(UnaryOpType=types.SimpleNamespace(GELU="GELU", GELU_TANH="GELU_TANH", SILU="SILU"),
                               UnaryWithParam=UnaryWithParam)
    monkeypatch.setitem(sys.modules, "ttnn", ns)
    return ns


def test_mlp_gelu_accurate_only_where_the_profile_asks(monkeypatch):
    """tt_transformers maps gelu_pytorch_tanh to UnaryWithParam(GELU, 1.0), ttnn's fast-approximate LUT GELU;
    accurate runs GELU_TANH, the tanh form gelu_pytorch_tanh names."""
    import types

    ttnn = _fake_ttnn(monkeypatch)
    for name, want in (("accurate", ("GELU_TANH", [])), ("fast", ("GELU", [1.0]))):
        args = types.SimpleNamespace(mlp_activation_type=ttnn.UnaryWithParam("GELU", 1.0))
        runtime.apply_mlp_activation(args, PROFILES[name])
        assert (args.mlp_activation_type.op_type, args.mlp_activation_type.params) == want, name
    args = types.SimpleNamespace(mlp_activation_type=ttnn.UnaryWithParam("SILU", 0.0))
    with pytest.raises(RuntimeError, match="GELU"):
        runtime.apply_mlp_activation(args, PROFILES["accurate"])


def test_decoder_norm_kernel_applies_inside_the_block_only(monkeypatch):
    import sys
    import types

    class RMSNorm:
        def __init__(self):
            self.compute_kernel_config_hifi2 = "upstream HiFi2"
    monkeypatch.setitem(sys.modules, "models", types.ModuleType("models"))
    monkeypatch.setitem(sys.modules, "models.common", types.ModuleType("models.common"))
    monkeypatch.setitem(sys.modules, "models.common.rmsnorm", types.SimpleNamespace(RMSNorm=RMSNorm))
    monkeypatch.setattr(runtime, "kernel_config", lambda mesh, k: (k.fidelity, k.fp32_acc))
    with runtime.decoder_norm_kernel("mesh", PROFILES["accurate"]):
        inside = RMSNorm()
    with runtime.decoder_norm_kernel("mesh", PROFILES["fast"]):
        fast = RMSNorm()
    after = RMSNorm()
    assert inside.compute_kernel_config_hifi2 == ("HiFi4", True)
    assert fast.compute_kernel_config_hifi2 == after.compute_kernel_config_hifi2 == "upstream HiFi2"
    with pytest.raises(ValueError), runtime.decoder_norm_kernel("mesh", PROFILES["accurate"]):
        raise ValueError("build failed")
    assert RMSNorm().compute_kernel_config_hifi2 == "upstream HiFi2"


def test_lm_head_kernel_per_profile(monkeypatch):
    import types

    monkeypatch.setattr(runtime, "kernel_config", lambda mesh, k: (k.fidelity, k.fp32_acc))
    for name, want in (("accurate", ("HiFi4", True)), ("fast", "upstream HiFi2")):
        head = types.SimpleNamespace(compute_kernel_config="upstream HiFi2")
        runtime.apply_lm_head_kernel(head, "mesh", PROFILES[name])
        assert head.compute_kernel_config == want, name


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
