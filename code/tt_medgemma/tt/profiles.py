"""Precision profiles for the TTNN port, one table with a `fast` and an `accurate` row.

Every precision choice the device graph makes is a field here. `runtime.py` turns a row into ttnn
objects; nothing else in tt/ picks a dtype or a math fidelity. Values are strings so this file imports
on a host without ttnn.

  accurate  bf16 weights everywhere. Every vision matmul, SDPA and every decoder linear, SDPA (prefill and
            decode), RMSNorm and the LM head at HiFi4 with fp32 dest accumulation. Decoder activations bf16 and
            KV cache bf16. The MLP's gelu_pytorch_tanh runs ttnn's tanh-form GELU (GELU_TANH, in fp32), the
            function the checkpoint names. This is the row the gates freeze on first.
            Changed 2026-12-17 after clean-room v2 FAILed (15 of 16 rows; packaging/evidence/p150/
            wavefive-r7-9700x/rootcause/). Teacher-forced on the fp32 tokens, the old row drifted 4.5x further
            from fp32 than bf16 CPU does at the last layer; four tt_transformers defaults the old row left in
            place were where the error entered, each found by feeding every layer, and every op inside three
            layers, the fp32 input:
              - MLP GELU in fast-approximate mode (tt_transformers maps gelu_pytorch_tanh to GELU with
                fast_and_approximate_mode, a 6-segment piecewise-linear LUT): MLP output 9-11x bf16 CPU's
                error in layers 12 and 18.
              - activations in bfloat8_b: with TensorGroup.ACTIVATION unset, prefill casts Q to bfloat8_b
                before SDPA and the attention output projection, the gated MLP product and the down projection
                write bfloat8_b.
              - decoder RMSNorm at HiFi2 (attention/MLP norms, q/k norms, final norm): attention norm 2-8x.
              - LM head at HiFi2 without fp32 accumulation: head-only logit error 4.9x.
            With all four, every layer's own error is 0.94x bf16 CPU's (max 1.07x) and the last layer 0.95x.
            Decode SDPA at HiFi4 + fp32 accumulation with the 256-row k chunk runs on the p150 (eager and
            traced) and takes decode's last-layer error a little closer to bf16 CPU's (1.19x to 1.12x with the
            erf-form GELU) at no measured cost.
            Speed: decode 30.0 -> 32.3 ms/token (the LM head is 2 of the 2.3 ms), prefill about +3% (rootcause/bench).
  fast      bfloat8_b vision and decoder linears; vision matmuls at HiFi4 and decoder linears at HiFi2, both with
            fp32 accumulation; decoder MLP at HiFi2 with fp16 accumulation (tt-metal's own default), KV cache
            bfloat8_b. Decoder embedding and norms stay bf16. At HiFi2 the vision matmuls put the whole forward
            from pixels below its frozen gate on the p150. bf16 vision weights at HiFi2 lift the logits above it
            but miss the decoder layer 7 and 8 gates of the same run: fp32 CPU fed those features dips there too,
            as it does on the accurate tower's features.
            tt-metal's `performance` row (bfp4 MLP at LoFi) is not a profile here: a yes/no answer can sit
            on a sub-logit margin (eval/analysis_fp32.txt). fast keeps tt_transformers' approximate GELU,
            HiFi2 norms and LM head, and its bfloat8_b activations, as it shipped.

Both rows run vision LayerNorm with fp32 accumulation. SigLIP's residual stream carries outlier channels
(|x| up to ~230), and upstream's bf16-accumulated LayerNorm alone scores PCC 0.976 on block 0's first
LayerNorm (eval/sim/diag_vision_l0_acc_upstream_ln.jsonl).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Kernel:
    fidelity: str  # "HiFi4" | "HiFi2" | "LoFi"
    fp32_acc: bool
    approx: bool = False
    packer_l1_acc: bool = True


HIFI4_FP32 = Kernel("HiFi4", True)
HIFI4_FP32_NOL1 = Kernel("HiFi4", True, packer_l1_acc=False)
HIFI2_FP32 = Kernel("HiFi2", True, approx=True)


@dataclass(frozen=True)
class Profile:
    name: str
    # vision tower and projector (gemma3 vision code reads these off ModelArgs)
    vision_weight_dtype: str
    vision_matmul: Kernel
    vision_sdpa: Kernel
    vision_layernorm: Kernel  # upstream TtLayerNorm hardcodes HiFi4 without fp32 acc; see vision.py
    # text decoder, in tt_transformers' own vocabulary (TensorGroup -> PrecisionSetting, OpGroup -> MathFidelitySetting)
    decoder_tensors: tuple[tuple[str, str], ...]
    decoder_ops: tuple[tuple[str, str], ...]
    lm_head_dtype: str
    # largest prefill SDPA q/k chunk (rows); None keeps tt_transformers' 256 from 2048 rows (64 below)
    sdpa_prefill_max_chunk: int | None = None
    # decode SDPA KV rows per chunk; None keeps the op's choice (largest power-of-2 divisor of the cache length, <= 512)
    sdpa_decode_k_chunk: int | None = None
    # decoder RMSNorm kernel (input, post-attention, pre/post-MLP, q/k and final norms); None keeps tt_transformers'
    # HiFi2 with fp32 accumulation
    decoder_norm: Kernel | None = None
    # LM head matmul kernel; None keeps tt_transformers' HiFi2 without fp32 accumulation
    lm_head: Kernel | None = None
    # MLP gelu_pytorch_tanh as ttnn's fast-approximate GELU (tt_transformers' mapping) or its tanh-form GELU_TANH
    mlp_gelu_approx: bool = True


_ALL_BF16 = (("FF1_FF3", "BF16"), ("FF2", "BF16"), ("WQKV", "BF16"), ("WO", "BF16"), ("KV_CACHE", "BF16"),
             ("ACTIVATION", "BF16"))
_ALL_BFP8 = (("FF1_FF3", "BFP8"), ("FF2", "BFP8"), ("WQKV", "BFP8"), ("WO", "BFP8"), ("KV_CACHE", "BFP8"))

PROFILES: dict[str, Profile] = {
    "accurate": Profile(
        "accurate",
        vision_weight_dtype="bfloat16",
        vision_matmul=HIFI4_FP32,
        vision_sdpa=HIFI4_FP32_NOL1,
        vision_layernorm=HIFI4_FP32_NOL1,
        decoder_tensors=_ALL_BF16,
        decoder_ops=(
            ("LI_FF1_FF3", "HIFI4_FP32"), ("LI_FF2", "HIFI4_FP32"),
            ("LI_QKV_PREFILL", "HIFI4_FP32"), ("LI_O_PREFILL", "HIFI4_FP32"), ("SDPA_PREFILL", "HIFI4_FP32"),
            # gemma3 ModelArgs forces decode SDPA to HiFi2 without accumulation (_force_sdpa_decode_hifi2_na);
            # with the 256-row k chunk below, HiFi4 + fp32 acc and the bf16 KV cache fit L1 on the p150
            ("LI_QKV_DECODE", "HIFI4_FP32"), ("LI_O_DECODE", "HIFI4_FP32"), ("SDPA_DECODE", "HIFI4_FP32"),
        ),
        lm_head_dtype="bfloat16",
        sdpa_prefill_max_chunk=128,  # 256-row chunks overflow L1 with fp32 SDPA accumulation and bf16 KV (I9)
        sdpa_decode_k_chunk=256,  # 512 bf16 KV rows per chunk clash with L1 at the first decode step
        decoder_norm=HIFI4_FP32,
        lm_head=HIFI4_FP32,
        mlp_gelu_approx=False,
    ),
    "fast": Profile(
        "fast",
        vision_weight_dtype="bfloat8_b",
        vision_matmul=HIFI4_FP32,
        vision_sdpa=HIFI4_FP32_NOL1,
        vision_layernorm=HIFI4_FP32_NOL1,
        decoder_tensors=_ALL_BFP8,
        decoder_ops=(
            ("LI_FF1_FF3", "HIFI2_FP16"), ("LI_FF2", "HIFI2_FP16"),
            ("LI_QKV_PREFILL", "HIFI2"), ("LI_O_PREFILL", "HIFI2"), ("SDPA_PREFILL", "HIFI4_FP16"),
            ("LI_QKV_DECODE", "HIFI2"), ("LI_O_DECODE", "HIFI2"), ("SDPA_DECODE", "HIFI2_NA"),
        ),
        lm_head_dtype="bfloat8_b",
    ),
}
