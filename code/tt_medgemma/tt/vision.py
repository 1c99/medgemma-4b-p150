"""SigLIP-So400m tower and multimodal projector on TTNN, one golden stage per call.

Built from tt-metal's gemma3 vision modules at the pinned SHA (Apache-2.0):
  models/demos/multimodal/gemma3/tt/siglip_vision_embedding.py  (patch embed via host unfold + ttnn.linear, pos emb)
  models/demos/multimodal/gemma3/tt/gemma_image_block.py        (LN, attention, MLP)
  models/tt_transformers/tt/multimodal/llama_layernorm.py       (post LayerNorm)
  models/demos/multimodal/gemma3/tt/multi_modal_projector.py    (avg-pool 4x4, RMSNorm, matmul)
The composition is `TtSiglipGemmaVisionModel` + `TtGemmaTransformerVision`, split so every golden stage
(`vision.embeddings`, `vision.layerNN`, `vision.post_layernorm`, `mm_projector`) can be read back.

Upstream `TtLayerNorm` (non-sharded path) runs `ttnn.layer_norm` at HiFi4 with fp32_dest_acc_en=False. With
SigLIP's outlier channels that alone drops one LayerNorm to PCC 0.976 (eval/sim/diag_vision_l0_acc_upstream_ln.jsonl), so every
vision LayerNorm here is rerun with the same weights under the profile's `vision_layernorm` kernel.

Upstream feeds an all-zero additive mask [B,1,4096,4096] to non-causal SDPA. That mask is a no-op, so this
port passes `mask=None` (same op, same `is_causal=False`) and saves 32 MiB of mask reads per layer.
"""

from __future__ import annotations

import torch

from tt_medgemma.tt.profiles import Profile
from tt_medgemma.tt.runtime import kernel_config, ttnn_dtype, vision_args

PREFIX = "model.vision_tower.vision_model."


class LayerNorm:
    """Upstream TtLayerNorm's weights, applied with an explicit compute kernel config."""

    def __init__(self, upstream, kernel):
        self.weight, self.bias, self.eps, self.kernel = upstream.weight, upstream.bias, upstream.eps, kernel

    def __call__(self, x):
        import ttnn

        return ttnn.layer_norm(x, weight=self.weight, bias=self.bias, epsilon=self.eps, compute_kernel_config=self.kernel)


class VisionTower:
    def __init__(self, mesh, args, state_dict, profile: Profile):
        import ttnn
        from models.demos.multimodal.gemma3.tt.multi_modal_projector import TtGemma3MultiModalProjector
        from models.demos.multimodal.gemma3.tt.siglip_vision_embedding import TtSiglipVisionEmbeddings
        from models.tt_transformers.tt.ccl import TT_CCL
        from models.tt_transformers.tt.multimodal.llama_layernorm import TtLayerNorm

        self.ttnn, self.mesh, self.state_dict = ttnn, mesh, state_dict
        self.args = vision_args(args, mesh, profile)
        self.dtype = ttnn_dtype(profile.vision_weight_dtype)
        self.tt_ccl = TT_CCL(mesh)
        self.n_layers = self.args.vision_n_layers
        self.ln_kernel = kernel_config(mesh, profile.vision_layernorm)
        self._blocks = {}
        a = self.args
        self.embeddings = TtSiglipVisionEmbeddings(
            mesh_device=mesh, state_dict=state_dict, state_dict_prefix=f"{PREFIX}embeddings.", dtype=self.dtype,
            image_size=a.vision_chunk_size, patch_size=a.vision_patch_size, num_channels=a.vision_in_channels,
            hidden_dim=a.vision_dim, bias=True,
        )
        self.ln_post = LayerNorm(TtLayerNorm(
            device=mesh, dim=a.vision_dim, state_dict=state_dict, state_dict_prefix=f"{PREFIX}ln_post.",
            weight_cache_path=a.weight_cache_path(self.dtype), weight_dtype=self.dtype, eps=a.norm_eps,
        ), self.ln_kernel)
        self.mmp = TtGemma3MultiModalProjector(
            mesh_device=mesh, state_dict=state_dict, state_dict_prefix="model.multi_modal_projector",
            image_size=a.vision_chunk_size, patch_size=a.vision_patch_size, hidden_size=a.vision_hidden_dim,
            mm_tokens_per_image=a.mm_tokens_per_image, weight_cache_path=a.weight_cache_path(self.dtype),
            layer_norm_eps=1e-06, dtype=self.dtype, configuration=a,
        )

    def block(self, i: int):
        if i not in self._blocks:
            from models.demos.multimodal.gemma3.tt.gemma_image_block import TtGemmaImageTransformerBlock

            blk = TtGemmaImageTransformerBlock(
                mesh_device=self.mesh, state_dict=self.state_dict, tt_ccl=self.tt_ccl,
                state_dict_prefix=f"{PREFIX}encoder.layers.{i}.", weight_cache_path=self.args.weight_cache_path(self.dtype),
                dtype=self.dtype, configuration=self.args,
            )
            blk.ln_1, blk.ln_2 = LayerNorm(blk.ln_1, self.ln_kernel), LayerNorm(blk.ln_2, self.ln_kernel)
            self._blocks[i] = blk
        return self._blocks[i]

    def to_device(self, x: torch.Tensor):
        """Host [B,S,H] -> device [B,1,S,H] bf16 tile, the layout the blocks take."""
        ttnn = self.ttnn
        return ttnn.from_torch(x.unsqueeze(1).to(torch.bfloat16), device=self.mesh, dtype=ttnn.bfloat16,
                               layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def to_host(self, t) -> torch.Tensor:
        ttnn = self.ttnn
        out = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        return out.reshape(out.shape[0], -1, out.shape[-1])

    def embed(self, pixel_values: torch.Tensor):
        x = self.embeddings(pixel_values)
        return self.ttnn.reshape(x, (x.shape[0], 1, x.shape[1], x.shape[2]))

    def run_block(self, i: int, x):
        return self.block(i)(x, mask=None)

    def post_layernorm(self, x):
        return self.ln_post(x)

    def project(self, x):
        """Post-LN tower output [B,1,4096,1152] -> image tokens [B,256,2560]."""
        return self.mmp(x[:, 0, :, :])

    def forward(self, pixel_values: torch.Tensor, on_stage=None, resume=None, n_blocks: int | None = None):
        """Full tower + projector; `on_stage(name, device_tensor)` sees every golden stage in order.
        `resume=(i, host_x)` restarts a chain at block i from a saved host copy of block i-1's output.
        `n_blocks` stops after that many blocks and returns the last block's output (no head)."""
        on_stage = on_stage or (lambda *_: None)
        if resume is None:
            start, x = 0, self.embed(pixel_values)
            on_stage("vision.embeddings", x)
        else:
            start, x = resume[0], self.to_device(resume[1])
        for i in range(start, self.n_layers if n_blocks is None else n_blocks):
            y = self.run_block(i, x)
            self.ttnn.deallocate(x)
            x = y
            on_stage(f"vision.layer{i:02d}", x)
        if n_blocks is not None:
            return x
        x = self.post_layernorm(x)
        on_stage("vision.post_layernorm", x)
        out = self.project(x)
        on_stage("mm_projector", out)
        return out
