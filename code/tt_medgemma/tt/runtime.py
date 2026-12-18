"""Device, weights and ModelArgs for the TTNN port. Runs inside the ttsim VM or on a p150 host.

The only place that turns a `profiles.Profile` row into ttnn objects.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import warnings
from contextlib import contextmanager
from pathlib import Path

from tt_medgemma.tt.profiles import Kernel, Profile
from tt_medgemma.weights import active

TT_METAL_SHA = "18b718f8cc9c9f15ecec754e28489d1dc915dd81"  # tag v0.81.0-rc1
# Data dir: the HF cache of the pinned weights (weights/), the tt weight cache (tt_cache/), the patched-module
# overlay (overlay/), local goldens (goldens/) and eval datasets. MEDGEMMA_TT_CACHE moves the tt weight cache alone.
DATA = Path(os.environ.get("TT_MEDGEMMA_DATA") or Path.home() / ".cache" / "tt_medgemma")
WEIGHTS = DATA / "weights" / active().hf_cache_dir
L1_SMALL = 32768
TRACE_REGION = 70_000_000  # tt-metal's models/model_trace_region_sizes.yaml entry for gemma-3-4b on bh_p150


def tt_metal_home() -> Path:
    if os.environ.get("TT_METAL_HOME"):
        return Path(os.environ["TT_METAL_HOME"])
    import importlib.util

    spec = importlib.util.find_spec("models")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"tt-metal not found: set TT_METAL_HOME to a tt-metal {TT_METAL_SHA[:8]} checkout "
                           "(or put its root on PYTHONPATH) to use the tt backend")
    return Path(next(iter(spec.submodule_search_locations))).parent


def check_tt_metal_pin() -> str:
    """HEAD of a tt-metal git checkout must be the pinned SHA. A tree without git metadata (a built image) is
    checked file by file instead: overlay.install() compares every patched file with the patch's pre-image blob."""
    home = tt_metal_home()
    if not (home / ".git").exists():
        return "no git metadata; patched files checked by blob hash"
    sha = subprocess.run(["git", "-C", str(home), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert sha == TT_METAL_SHA, f"tt-metal at {sha}, this package is pinned to {TT_METAL_SHA}"
    return sha


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def weights_fingerprint(weights_dir: Path, cache: Path) -> str:
    """12 hex digits over config.json and the sha256 of every safetensors shard. Shard hashes are memoised in
    `<cache>/fingerprints.json` by path, size and mtime, so only the first start on new weights reads them all."""
    memo_file = cache / "fingerprints.json"
    try:
        memo = json.loads(memo_file.read_text())
    except (OSError, ValueError):
        memo = {}
    h = hashlib.sha256((weights_dir / "config.json").read_bytes())
    for shard in sorted(weights_dir.glob("*.safetensors")):
        st = shard.stat()
        key = f"{shard.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        if key not in memo:
            memo[key] = _sha256_file(shard)
        h.update(f"{shard.name}:{memo[key]}".encode())
    cache.mkdir(parents=True, exist_ok=True)
    tmp = memo_file.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(memo, indent=1, sort_keys=True) + "\n")
    tmp.replace(memo_file)
    return h.hexdigest()[:12]


def set_env(profile: Profile, cache_tag: str = "", weights_dir: Path | None = None) -> None:
    """HF_MODEL points at a local copy of the weights. tt-metal names weight cache files by tensor key only, not by
    dtype or value, and loads a cached file instead of the state dict it is given. So the cache directory is
    `<profile>-<weights fingerprint>`: other weights (a fine-tune, another revision) never load this cache. A run whose
    state dict differs from the checkpoint (a perturbed negative control) also passes a `cache_tag`."""
    weights = Path(weights_dir or WEIGHTS)
    os.environ["HF_MODEL"] = str(weights)
    cache = Path(os.environ.get("MEDGEMMA_TT_CACHE") or DATA / "tt_cache")
    name = f"{profile.name}-{weights_fingerprint(weights, cache)}" + (f"-{cache_tag}" if cache_tag else "")
    os.environ["TT_CACHE_PATH"] = str(cache / name)
    os.environ.setdefault("MESH_DEVICE", "P150")
    # gemma3 ModelArgs keys the prefill chunk by model name: "medgemma-4b" gets 128 (x1024 tokens) on a P150, any other
    # name 4. The env value applies only where the name has no entry, so it gives MedGemma-1.5-4B MedGemma-4B's 128.
    os.environ.setdefault("MAX_PREFILL_CHUNK_SIZE", "128")


DISPATCH_ENV = "TT_DISPATCH_CORE_TYPE"
DISPATCH_MODES = ("eth", "worker", "auto")
ETH_PATCH_MARKER = "single_chip_arch_1cq_no_dispatch_s"  # a symbol the Blackhole ETH-dispatch patch adds to tt-metal


def eth_dispatch_available() -> bool:
    """True when the tt-metal tree has the Blackhole ETH-dispatch patch (marker in dispatch/topology.cpp)."""
    try:
        return ETH_PATCH_MARKER in (tt_metal_home() / "tt_metal/impl/dispatch/topology.cpp").read_text(errors="ignore")
    except (OSError, RuntimeError):
        return False


def resolve_dispatch(value: str | None = None) -> str:
    """`eth` or `worker`. TT_DISPATCH_CORE_TYPE unset is `eth`, what every recorded ttsim run used; `worker` is the
    stock Tensix-column dispatch (an 11x10 grid on a p150) and the first fallback if the chip does not open with ETH
    dispatch; `auto` picks `eth` when the tree has the Blackhole ETH-dispatch patch, else `worker` with a warning."""
    mode = (value or os.environ.get(DISPATCH_ENV) or "eth").strip().lower()
    if mode not in DISPATCH_MODES:
        raise ValueError(f"{DISPATCH_ENV}={mode!r}: expected one of {DISPATCH_MODES}")
    if mode != "auto":
        return mode
    if eth_dispatch_available():
        return "eth"
    warnings.warn(f"{DISPATCH_ENV}=auto: tt-metal has no Blackhole ETH-dispatch patch "
                  "(tt_metal/impl/dispatch/topology.cpp); opening with worker dispatch", RuntimeWarning, stacklevel=2)
    return "worker"


def decode_trace_default() -> bool:
    """Decode replays a captured trace on hardware; MEDGEMMA_DECODE_TRACE=0/1 overrides. Off on ttsim, where every
    recorded run was untraced."""
    v = os.environ.get("MEDGEMMA_DECODE_TRACE")
    if v:
        return v.strip().lower() not in ("0", "false", "no", "off")
    return not os.environ.get("TT_METAL_SIMULATOR")


@contextmanager
def open_mesh(dispatch: str | None = None):
    import ttnn

    kwargs = {"mesh_shape": ttnn.MeshShape(1, 1), "l1_small_size": L1_SMALL}
    if decode_trace_default():
        kwargs["trace_region_size"] = TRACE_REGION
    if resolve_dispatch(dispatch) == "eth":
        kwargs["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
    mesh = ttnn.open_mesh_device(**kwargs)
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)


def ttnn_dtype(name: str):
    import ttnn

    return {"bfloat16": ttnn.bfloat16, "bfloat8_b": ttnn.bfloat8_b}[name]


def kernel_config(mesh, k: Kernel):
    import ttnn

    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=getattr(ttnn.MathFidelity, k.fidelity),
        math_approx_mode=k.approx,
        fp32_dest_acc_en=k.fp32_acc,
        packer_l1_acc=k.packer_l1_acc,
    )


def _apply_decoder_precision(args, profile: Profile) -> None:
    from models.tt_transformers.tt.model_config import (
        MathFidelitySetting, ModelOptimizations, OpGroup, PrecisionSetting, TensorGroup,
    )

    conf = ModelOptimizations({
        "TensorPrecision": {TensorGroup[k]: PrecisionSetting[v] for k, v in profile.decoder_tensors},
        "OpFidelity": {OpGroup[k]: MathFidelitySetting[v] for k, v in profile.decoder_ops},
    })
    conf.__name__ = profile.name
    for decoder_id in list(args.optimizations.decoder_optimizations):
        args.optimizations.set_decoder_conf(decoder_id, conf)
    args.model_config["DECODERS_OPTIMIZATIONS"] = args.optimizations


def apply_mlp_activation(args, profile: Profile) -> None:
    """tt_transformers maps gelu_pytorch_tanh to GELU with fast_and_approximate_mode (UnaryWithParam(GELU, 1.0)), a
    piecewise-linear LUT; a profile without `mlp_gelu_approx` runs ttnn's GELU_TANH, the tanh form in fp32 that
    gelu_pytorch_tanh names."""
    if profile.mlp_gelu_approx:
        return
    import ttnn

    act = args.mlp_activation_type
    if getattr(act, "op_type", act) != ttnn.UnaryOpType.GELU:
        raise RuntimeError(f"profile {profile.name}: expected a GELU MLP activation, ModelArgs has {act}")
    args.mlp_activation_type = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH)


@contextmanager
def decoder_norm_kernel(mesh, profile: Profile):
    """tt_transformers' RMSNorm fixes its kernel (HiFi2, fp32 accumulation) in __init__; the decoder's norms built
    inside this block (the four block norms, the q/k norms and the final norm) take the profile's `decoder_norm`."""
    if profile.decoder_norm is None:
        yield
        return
    from models.common.rmsnorm import RMSNorm

    cfg, init = kernel_config(mesh, profile.decoder_norm), RMSNorm.__init__

    def init_with_kernel(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.compute_kernel_config_hifi2 = cfg  # the one kernel RMSNorm.forward passes to ttnn.rms_norm
    RMSNorm.__init__ = init_with_kernel
    try:
        yield
    finally:
        RMSNorm.__init__ = init


def apply_lm_head_kernel(lm_head, mesh, profile: Profile) -> None:
    """tt_transformers' LMHead runs HiFi2 without fp32 accumulation; a profile's `lm_head` kernel replaces it."""
    if profile.lm_head is not None:
        lm_head.compute_kernel_config = kernel_config(mesh, profile.lm_head)


def cap_sdpa_prefill_chunks(args, profile: Profile) -> None:
    """Wrap ModelArgs' prefill SDPA program config so no q/k chunk exceeds the profile's cap."""
    cap = profile.sdpa_prefill_max_chunk
    if cap is None:
        return
    import ttnn

    upstream = args.get_attn_sdpa_prefill_program_config

    def capped(seq_len, chunk_start_idx=None):
        cfg = upstream(seq_len, chunk_start_idx)
        if max(cfg.q_chunk_size, cfg.k_chunk_size) <= cap:
            return cfg
        return ttnn.SDPAProgramConfig(compute_with_storage_grid_size=cfg.compute_with_storage_grid_size,
                                      exp_approx_mode=False, q_chunk_size=min(cfg.q_chunk_size, cap),
                                      k_chunk_size=min(cfg.k_chunk_size, cap))

    args.get_attn_sdpa_prefill_program_config = capped


def pin_sdpa_decode_chunk(args, profile: Profile) -> None:
    """Fix the decode SDPA k_chunk through gemma3 ModelArgs' own hook (force_fixed_decode_k_chunk, read by its
    get_attn_sdpa_decode_program_config)."""
    if profile.sdpa_decode_k_chunk is not None:
        args.force_fixed_decode_k_chunk = True
        args._gemma3_sdpa_decode_k_chunk_override = profile.sdpa_decode_k_chunk


def make_args(mesh, profile: Profile, max_seq_len: int = 1024, cache_tag: str = "", weights_dir: Path | None = None):
    """gemma3 ModelArgs with the profile's decoder precision written over gemma3's single-device
    defaults (it forces SDPA prefill to HiFi4 without fp32 acc and SDPA decode to HiFi2-NA), and its MLP GELU."""
    set_env(profile, cache_tag, weights_dir)
    from models.demos.multimodal.gemma3.tt.model_config import ModelArgs

    args = ModelArgs(mesh, max_batch_size=1, max_seq_len=max_seq_len)
    _apply_decoder_precision(args, profile)
    apply_mlp_activation(args, profile)
    cap_sdpa_prefill_chunks(args, profile)
    pin_sdpa_decode_chunk(args, profile)
    return args


def vision_args(args, mesh, profile: Profile):
    """A copy of ModelArgs whose shared compute-kernel attributes carry the vision row of the profile.
    The gemma3 vision attention and MLP read `compute_kernel_config_hifi4` and `_sdpa` off ModelArgs; a
    copy keeps the decoder's lookups (which resolve through the same attribute names) untouched."""
    v = copy.copy(args)
    v.compute_kernel_config_hifi4 = kernel_config(mesh, profile.vision_matmul)
    v.compute_kernel_config_hifi2 = kernel_config(mesh, profile.vision_matmul)
    v.compute_kernel_config_sdpa = kernel_config(mesh, profile.vision_sdpa)
    return v
