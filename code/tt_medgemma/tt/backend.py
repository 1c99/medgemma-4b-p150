"""The `tt` eval backend: host-encoded batch in, next-token logits or greedy tokens out, all on device.

Prefill runs the device vision tower (when the prompt has an image), the device token embedding, the host
image-token merge of gemma_e2e_model.prepare_inputs_prefill, and the layer-by-layer device decoder with the
image-block mask from patches/0001. The prefill fills every layer's KV cache. `generate` then decodes one token per
device forward at the next position (`TextDecoder.decode`, a replayed trace on hardware; MEDGEMMA_DECODE_TRACE=0 runs
it untraced). MEDGEMMA_DECODE=reprefill instead re-runs prefill on the
grown prompt for every token, a debug fallback that keeps every token on the prefill path.
"""

from __future__ import annotations

import atexit
import os
from contextlib import ExitStack
from pathlib import Path

import torch

from tt_medgemma.tt.profiles import PROFILES

# One uint8 level after Gemma3's rescale to [-1, 1]. The VM's transformers 5.12.1 resizes 12.7% of the chest X-ray's
# pixel values one level away from the Mac goldens' 5.20.2 (eval/server_encoding_vm_cxr_describe.json; fp32's first
# token does not move, eval/cpu_first_token_feature_sensitivity_cxr_describe.json), so pinned features made from the
# golden pixel_values are the ones cpu_fp32 saw, and a VM-encoded batch of the same image may differ by this much.
PIXEL_STEP = 2 / 255 + 1e-6
DECODE_MODES = ("kv", "reprefill")


def decode_mode_default() -> str:
    mode = (os.environ.get("MEDGEMMA_DECODE") or "kv").strip().lower()
    if mode not in DECODE_MODES:
        raise ValueError(f"MEDGEMMA_DECODE={mode!r}: expected one of {DECODE_MODES}")
    return mode


class DeviceOutputError(RuntimeError):
    """A device output no model produces (non-finite, or logits all equal). Raised instead of answering: argmax of
    such logits is token 0 (pad), which would come back as an empty 200 answer."""


def check_output(name: str, t: torch.Tensor, constant_ok: bool = True) -> torch.Tensor:
    bad = int((~torch.isfinite(t)).sum())
    if bad:
        raise DeviceOutputError(f"{name}: {bad} of {t.numel()} values are not finite")
    if not constant_ok and t.numel() > 1 and bool((t == t.flatten()[0]).all()):
        raise DeviceOutputError(f"{name}: all {t.numel()} values are constant ({float(t.flatten()[0])})")
    return t


class TTSession:
    MAX_SEQ_LEN = 4096
    decode_mode = "kv"

    def __init__(self, profile_name: str, vision_features: tuple[torch.Tensor, torch.Tensor] | None = None,
                 weights_dir: Path | None = None, decode_mode: str | None = None):
        """vision_features: (pixel_values, device mm_projector output) from an earlier device run on the same
        pixels. Prefill then reuses it and refuses any other image instead of running the tower again.
        weights_dir: a local snapshot of the pinned weights (default: the data dir's HF cache).
        decode_mode: "kv" (default, MEDGEMMA_DECODE) or "reprefill". KV decode keeps the layers resident."""
        from tt_medgemma.tt.overlay import install

        install()
        from tt_medgemma.tt.decoder import TextDecoder, padded_len
        from tt_medgemma.tt.runtime import check_tt_metal_pin, make_args, open_mesh, resolve_dispatch

        check_tt_metal_pin()
        self.decode_mode = decode_mode or decode_mode_default()
        if self.decode_mode not in DECODE_MODES:
            raise ValueError(f"decode_mode {self.decode_mode!r}: expected one of {DECODE_MODES}")
        self.profile = PROFILES[profile_name]
        self._stack = ExitStack()
        atexit.register(self._stack.close)
        self.dispatch = resolve_dispatch()
        self.mesh = self._stack.enter_context(open_mesh(self.dispatch))
        try:
            g = self.mesh.compute_with_storage_grid_size()
            self.grid = (g.x, g.y)
            self.args = make_args(self.mesh, self.profile, max_seq_len=self.MAX_SEQ_LEN, weights_dir=weights_dir)
            self.state_dict = self.args.load_state_dict()
            self.decoder = TextDecoder(self.mesh, self.args, self.state_dict, self.profile,
                                       resident=True if self.decode_mode == "kv" else None)
            self._stack.callback(self.decoder.release_trace)
        except BaseException:
            self._stack.close()
            raise
        self._vision = None
        self._image = vision_features  # (pixel_values, device features): generate() re-prefills the same image
        self._pinned = vision_features is not None
        self._padded_len = padded_len

    def close(self) -> None:
        self._stack.close()

    @property
    def vision(self):
        if self._vision is None:
            from tt_medgemma.tt.vision import VisionTower

            self.decoder.release_trace()  # the tower's weights may land on the decode trace's scratch
            self._vision = VisionTower(self.mesh, self.args, self.state_dict, self.profile)
        return self._vision

    def image_features(self, pixels: torch.Tensor) -> torch.Tensor:
        if self._pinned:
            if (self._image[0] - pixels).abs().max() > PIXEL_STEP:
                raise ValueError("pinned device vision features belong to other pixel_values")
        elif self._image is None or not torch.equal(self._image[0], pixels):
            import ttnn

            feats = check_output("image features", ttnn.to_torch(self.vision.forward(pixels)).float())
            self._image = (pixels, feats)
        return self._image[1]

    def next_token_logits(self, batch) -> torch.Tensor:
        ids = batch["input_ids"]
        emb = self.decoder.embed(ids)
        tt = batch.get("token_type_ids")
        is_image = (tt[0] == 1) if tt is not None else torch.zeros(ids.shape[1], dtype=torch.bool)
        masks = None
        if is_image.any():
            from models.demos.multimodal.gemma3.tt.prefill_mask import prefill_masks, prefill_masks_to_device

            emb[0, is_image] = self.image_features(batch["pixel_values"].float()).reshape(-1, emb.shape[-1])
            pad = torch.zeros(self._padded_len(ids.shape[1]) - ids.shape[1], dtype=torch.bool)
            masks = prefill_masks_to_device(prefill_masks(torch.cat([is_image, pad]), self.args.sliding_window), self.mesh)
        return check_output("decoder logits", self.decoder.prefill(emb, attn_masks=masks), constant_ok=False)

    def decode_logits(self, token: int, pos: int) -> torch.Tensor:
        return check_output("decode logits", self.decoder.decode(token, pos), constant_ok=False)

    def generate(self, batch, max_new_tokens: int, stop_ids) -> list[int]:
        """Greedy tokens: one prefill, then one decode forward per further token at positions S, S+1, ..."""
        if self.decode_mode == "reprefill":
            return self._generate_reprefill(batch, max_new_tokens, stop_ids)
        pos = int(batch["input_ids"].shape[1])
        logits, out = self.next_token_logits(batch), []
        while True:
            tok = int(logits.argmax())
            out.append(tok)
            if tok in stop_ids or len(out) == max_new_tokens:
                return out
            logits = self.decode_logits(tok, pos)
            pos += 1

    def _generate_reprefill(self, batch, max_new_tokens: int, stop_ids) -> list[int]:
        batch = dict(batch)
        out = []
        for _ in range(max_new_tokens):
            tok = int(self.next_token_logits(batch).argmax())
            out.append(tok)
            if tok in stop_ids:
                break
            one = torch.tensor([[tok]])
            batch["input_ids"] = torch.cat([batch["input_ids"], one], dim=1)
            batch["attention_mask"] = torch.cat([batch["attention_mask"], torch.ones_like(one)], dim=1)
            if "token_type_ids" in batch:
                batch["token_type_ids"] = torch.cat([batch["token_type_ids"], torch.zeros_like(one)], dim=1)
        return out
