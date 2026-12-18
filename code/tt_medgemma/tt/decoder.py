"""Gemma3-4B text decoder on TTNN: prefill (one golden stage per layer) and KV-cache decode.

Reuses tt-metal at the pinned SHA (Apache-2.0): `models/tt_transformers/tt/model.py` (`Transformer` for the
scaled embedding, RoPE tables, final RMSNorm and LM head), `decoder.py` (`TransformerBlock`), with the gemma3
`ModelArgs` (`models/demos/multimodal/gemma3/tt/model_config.py`). With `resident` (default on hardware) each layer
is built once and stays on device (the 34 bf16 layers are about 7.2 GiB of a p150's 32 GB). Without it (default on
ttsim, whose host memory is the limit) layers are built one at a time and freed after use, so a prefill holds one
layer's weights on device. MEDGEMMA_RESIDENT_LAYERS=0/1 overrides. Layer outputs are read back to the host only for
an `on_stage` callback.

Prefill fills each block's KV cache (`attention.py` `fill_cache`); `decode` then runs tt_transformers' own decode
forward (`model.py` `ttnn_decode_forward`) over the same resident blocks for one token at a position. The cache lives
in the blocks, so decode needs resident layers.

With `trace_enabled` (default on hardware, `runtime.decode_trace_default`) decode is captured once as a ttnn trace,
as tt_transformers' Generator does (`generator.py` `_prepare_decode_trace_text`, `_decode_forward_trace_text`): the
first step runs eagerly (compiling the decode programs), then the token, position and RoPE index inputs are
preallocated on device and one decode forward is captured over them and the fixed-shape KV caches. Each later step
writes its inputs into those buffers and replays. Buffers the trace used as scratch are free to the allocator after
capture and replay overwrites them, so the trace is released before anything that allocates long-lived device memory:
a compile (kernel binaries), seen as program-cache growth at the next decode, and a vision tower build
(`release_trace`).

`attn_masks` is the (global, local) pair from tt-metal's `gemma3/tt/prefill_mask.py`, which exists only with
this repo's patch installed (`tt_medgemma.tt.overlay`). Without it prefill is tt-metal's causal SDPA.
"""

from __future__ import annotations

import copy
import os
import warnings
from dataclasses import dataclass

import torch

from tt_medgemma.tt.profiles import Profile
from tt_medgemma.tt.runtime import apply_lm_head_kernel, decode_trace_default, decoder_norm_kernel, ttnn_dtype

TILE_SEQ = 128  # tt_transformers prefill asserts seq_len % 128 == 0


def padded_len(s: int) -> int:
    """Prefill rows for an s-token prompt. Up to 512 rows: the next multiple of 128 (no reshape applies there). Above
    512: the next power of two, as tt_transformers' own get_padded_prefill_len, because from 512 rows its KV-fill
    shard and MLP need multiples of 512, above 1024 its attention output multiples of 1024, and above 2048 its QKV
    matmul multiples of 2048."""
    return -(-s // TILE_SEQ) * TILE_SEQ if s <= 512 else 1 << (s - 1).bit_length()


def resident_default() -> bool:
    v = os.environ.get("MEDGEMMA_RESIDENT_LAYERS")
    if v:
        return v.strip().lower() not in ("0", "false", "no", "off")
    return not os.environ.get("TT_METAL_SIMULATOR")


@dataclass
class DecodeTrace:
    id: int
    inputs: list  # device tokens, current_pos, rope_idxs, page_table (None), as prepare_decode_inputs_host orders them
    logits: object  # device tensor each replay writes
    programs: int  # program cache entries when captured


class TextDecoder:
    def __init__(self, mesh, args, state_dict, profile: Profile, resident: bool | None = None,
                 trace: bool | None = None):
        import ttnn
        from models.tt_transformers.tt.model import Transformer

        self.ttnn, self.mesh, self.args, self.state_dict, self.profile = ttnn, mesh, args, state_dict, profile
        self.dtype = ttnn_dtype(profile.lm_head_dtype)
        shell_args = copy.copy(args)
        shell_args.n_layers = 0  # embedding, RoPE, norm and LM head only; layers come from layer()
        with decoder_norm_kernel(mesh, profile):
            self.shell = Transformer(args=shell_args, dtype=self.dtype, mesh_device=mesh, state_dict=state_dict,
                                     weight_cache_path=args.weight_cache_path(self.dtype))
        apply_lm_head_kernel(self.shell.lm_head, mesh, profile)
        self.n_layers = args.n_layers
        self.resident = resident_default() if resident is None else resident
        self._blocks = {}
        self.trace_enabled = decode_trace_default() if trace is None else trace
        self._trace: DecodeTrace | None = None

    def layer(self, i: int):
        from models.tt_transformers.tt.decoder import TransformerBlock

        with decoder_norm_kernel(self.mesh, self.profile):
            return TransformerBlock(args=self.args, mesh_device=self.mesh, tt_ccl=self.shell.tt_ccl, dtype=self.dtype,
                                    state_dict=self.state_dict,
                                    weight_cache_path=self.args.weight_cache_path(self.dtype),
                                    layer_num=i, transformation_mats=self.shell.trans_mats_dict)

    def block(self, i: int):
        if not self.resident:
            return self.layer(i)
        if i not in self._blocks:
            self._blocks[i] = self.layer(i)
        return self._blocks[i]

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[1,S] ids -> host [1,S,dim] scaled embeddings, as gemma_e2e_model.prepare_inputs_prefill reads them back."""
        ttnn = self.ttnn
        tokens = ttnn.from_torch(input_ids.reshape(1, 1, 1, -1), device=self.mesh, dtype=ttnn.uint32,
                                 layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        out = ttnn.to_torch(self.shell.embd(tokens)).float()
        return out.reshape(1, input_ids.shape[-1], -1)

    def to_device(self, x: torch.Tensor):
        """Host [1,S,dim] -> padded device residual [1,1,P,dim]."""
        s = x.shape[1]
        x = torch.nn.functional.pad(x, (0, 0, 0, padded_len(s) - s))
        return self.ttnn.unsqueeze_to_4D(self.args.prepare_residual_tensor_prefill(x.to(torch.bfloat16)))

    def to_host(self, t, s: int) -> torch.Tensor:
        return self.ttnn.to_torch(t).float().reshape(1, -1, self.args.dim)[:, :s]

    def rot_mats(self, p: int):
        g, l = self.shell.rope_setup, self.shell.rope_local_setup
        return ([g.cos_matrix_prefill[:, :, :p, :], g.sin_matrix_prefill[:, :, :p, :]],
                [l.cos_matrix_prefill[:, :, :p, :], l.sin_matrix_prefill[:, :, :p, :]])

    def run_layer(self, block, x, rot, attn_masks=None):
        from models.tt_transformers.tt.common import Mode

        kw = {}
        if attn_masks is not None:
            kw = {"attn_mask_global": attn_masks[0], "attn_mask_local": attn_masks[1]}
        return block(x, None, rot_mats_global=rot[0], rot_mats_local=rot[1], user_id=0, mode=Mode.PREFILL, **kw)

    def final_norm(self, x):
        from models.tt_transformers.tt.common import Mode

        return self.shell.norm(x, mode=Mode.PREFILL, norm_config=self.args.get_norm_config("lm_head", Mode.PREFILL, None))

    def lm_head_last(self, normed, last: int) -> torch.Tensor:
        """Logits [vocab] at position `last`, from the 32-row tile that holds it (as Transformer.forward slices)."""
        from models.tt_transformers.tt.common import Mode

        ttnn = self.ttnn
        start = (last // 32) * 32
        rows = ttnn.slice(normed, (0, 0, start, 0), (1, 1, start + 32, normed.shape[-1]))
        mem = self.args.get_lm_head_input_mem_config(Mode.PREFILL, None)
        if mem.is_sharded():
            rows = ttnn.interleaved_to_sharded(rows, mem)
        logits = self.shell._apply_final_logit_softcapping(self.shell.lm_head(rows))
        logits = ttnn.to_memory_config(logits, ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.to_torch(logits).float().reshape(32, -1)[last - start, : self.args.vocab_size]

    def decode(self, token: int, pos: int, layers=None) -> torch.Tensor:
        """Feed `token` at position `pos` (its K/V are written there; sliding layers attend to the last
        `sliding_window` positions) and return the fp32 logits [vocab] that follow it. `layers` is a chain prefix
        for a device smoke check; it must be the same layers the prefill ran, and it always runs untraced."""
        if not self.resident:
            raise RuntimeError("KV decode needs resident layers: the KV cache lives in each block")
        if layers is not None or not self.trace_enabled:
            return self._decode_eager(token, pos, layers)
        if self._trace is not None and self._trace.programs != self.mesh.num_program_cache_entries():
            self.release_trace()
        if self._trace is None:
            logits = self._decode_eager(token, pos)
            try:
                self._trace = self._capture(token, pos)
            except Exception as e:  # noqa: BLE001 - any capture failure leaves untraced decode working
                warnings.warn(f"decode trace capture failed, decoding untraced: {e}", RuntimeWarning, stacklevel=2)
                self.trace_enabled = False
            return logits
        ttnn = self.ttnn
        for host, dev in zip(self._decode_inputs_host(token, pos), self._trace.inputs):
            if host is not None:
                ttnn.copy_host_to_device_tensor(host, dev)
        ttnn.execute_trace(self.mesh, self._trace.id, cq_id=0, blocking=False)
        return self._logits_to_host(self._trace.logits)

    def release_trace(self) -> None:
        if self._trace is not None:
            trace, self._trace = self._trace, None
            self.ttnn.release_trace(self.mesh, trace.id)

    def _decode_inputs_host(self, token: int, pos: int):
        return self.shell.prepare_decode_inputs_host(torch.tensor([token]), torch.tensor([pos]))

    def _first_row(self, logits):
        """Decode logits come back untilized as 32 rows (the batch padded to a tile); only row 0 is the user's, so the
        device slices it out and the host reads 1/32 of the bytes."""
        return self.ttnn.slice(logits, (0, 0, 0, 0), (1, 1, 1, logits.shape[-1]))

    def _logits_to_host(self, logits) -> torch.Tensor:
        return self.ttnn.to_torch(logits).float().reshape(-1, logits.shape[-1])[0, : self.args.vocab_size]

    def _decode_eager(self, token: int, pos: int, layers=None) -> torch.Tensor:
        self.shell.layers = [self.block(i) for i in (layers if layers is not None else range(self.n_layers))]
        tokens, current_pos, rot_idxs, _ = self.shell.prepare_inputs_decode(torch.tensor([token]), torch.tensor([pos]))
        logits, _ = self.shell.ttnn_decode_forward(tokens, current_pos, rot_mat_idxs=rot_idxs)
        return self._logits_to_host(self._first_row(logits))

    def _capture(self, token: int, pos: int) -> DecodeTrace:
        """Capture one decode forward over freshly allocated input buffers. Capture records without running, so the
        K/V the eager step just wrote stay as they are."""
        ttnn = self.ttnn
        inputs = [None if t is None else ttnn.to_device(t, device=self.mesh) for t in self._decode_inputs_host(token, pos)]
        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            try:
                logits, _ = self.shell.ttnn_decode_forward(inputs[0], inputs[1], rot_mat_idxs=inputs[2],
                                                           page_table=inputs[3])
                logits = self._first_row(logits)
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        except BaseException:
            ttnn.release_trace(self.mesh, tid)
            raise
        return DecodeTrace(tid, inputs, logits, self.mesh.num_program_cache_entries())

    def prefill(self, inputs_embeds: torch.Tensor, attn_masks=None, layers=None, on_stage=None, start=0):
        """Chained prefill from host embeddings; returns last-token logits. `on_stage(name, host_tensor)`.
        With `start=i`, `inputs_embeds` is a saved host copy of layer i-1's output and the chain resumes at layer i."""
        s = inputs_embeds.shape[1]
        rot = self.rot_mats(padded_len(s))
        x = self.to_device(inputs_embeds)
        for i in layers if layers is not None else range(start, self.n_layers):
            y = self.run_layer(self.block(i), x, rot, attn_masks)
            self.ttnn.deallocate(x)
            x = y
            if on_stage is not None:
                on_stage(f"decoder.layer{i:02d}", self.to_host(x, s))
        normed = self.final_norm(x)
        if on_stage is not None:
            on_stage("decoder.final_norm", self.to_host(normed, s))
        logits = self.lm_head_last(normed, s - 1)
        if on_stage is not None:
            on_stage("prefill.logits_last", logits)
        return logits
