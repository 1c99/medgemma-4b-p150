"""Python API: ``MedGemma.from_pretrained(...)`` and ``model(prompt, image=...)``, shared by the server.

Two backends run the same host code (pinned processor, chat template, greedy decoding, stop ids):

  tt        TTNN on one Blackhole p150 (or the ttsim simulator), precision from ``tt/profiles.py``.
  cpu_fp32  the fp32 CPU reference (HF ``Gemma3ForConditionalGeneration``, eager attention).

``MEDGEMMA_BACKEND`` picks one (default ``tt``); a ``tt`` start that fails raises, it never falls back to CPU.
Weights resolve before any device opens: ``weights_dir``, then ``MEDGEMMA_WEIGHTS_DIR``, then the HF snapshot
of ``model_id`` at its pinned revision (gated: an HF login that accepted the terms). ``model_id`` defaults to the
``MEDGEMMA_MODEL`` checkpoint: ``google/medgemma-4b-it``, or ``google/medgemma-1.5-4b-it`` with
``MEDGEMMA_MODEL=medgemma-1.5-4b-it``. Both run the same TTNN implementation (``weights.py``).
"""

from __future__ import annotations

import io
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tt_medgemma import PACKAGE_REPO, __version__
from tt_medgemma.weights import MEDGEMMA_4B_IT, active, spec_for_repo

BACKENDS = ("tt", "cpu_fp32")
PROFILES = ("fast", "accurate")
ALLOW_PATTERNS = (
    "config.json", "generation_config.json", "model-*.safetensors", "model.safetensors.index.json",
    "preprocessor_config.json", "processor_config.json", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "added_tokens.json", "chat_template.jinja",
)


class InputError(ValueError):
    """A request the model refuses (the server answers 400)."""


@dataclass
class MedGemmaOutput:
    text: str
    token_ids: list[int]
    finish_reason: str  # "stop" (a stop token was generated) or "length" (max_new_tokens reached)
    prompt_tokens: int
    backend: str
    profile: str
    timing_ms: dict[str, float] = field(default_factory=dict)
    weights: str = ""  # repo@revision of the weights that produced this output

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": MedGemma.MODEL_NAME, "weights": self.weights or f"{MedGemma.DEFAULT_REPO}@{MedGemma.DEFAULT_REVISION}",
            "backend": self.backend, "profile": self.profile, "text": self.text, "token_ids": list(self.token_ids),
            "finish_reason": self.finish_reason,
            "usage": {"prompt_tokens": self.prompt_tokens, "completion_tokens": len(self.token_ids),
                      "total_tokens": self.prompt_tokens + len(self.token_ids)},
            "timing_ms": dict(self.timing_ms),
        }


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"{MedGemma.ENV_PREFIX}_{name}") or default


def image_pixel_cap(env=None) -> int:
    """MEDGEMMA_MAX_IMAGE_PIXELS, read and checked when the model or server starts; that cap is applied to every image."""
    env = os.environ if env is None else env
    raw = env.get(f"{MedGemma.ENV_PREFIX}_MAX_IMAGE_PIXELS") or str(MedGemma.MAX_IMAGE_PIXELS)
    try:
        cap = int(raw)
    except ValueError:
        cap = 0
    if cap <= 0:
        raise ValueError(f"MEDGEMMA_MAX_IMAGE_PIXELS={raw!r}: expected a positive integer")
    return cap


def png_bit_depth(src) -> int:
    """The IHDR bit depth (byte 24) of PNG bytes or a PNG file."""
    if isinstance(src, (bytes, bytearray)):
        return src[24]
    with open(src, "rb") as f:
        return f.read(25)[24]


def load_image(image, max_pixels: int | None = None):
    """Path, bytes, PIL image or HxWx3 uint8 array -> RGB PIL image. Encoded images must be PNG or JPEG.
    max_pixels is the cap a caller fixed at startup; without it MEDGEMMA_MAX_IMAGE_PIXELS is read now.
    Images deeper than 8 bits per channel (PIL modes I;16*, I, F; non-uint8 arrays) are refused: converting them to
    RGB clips every value above 255, so a 12- or 16-bit X-ray would come out nearly all white. 16-bit colour PNGs
    (which Pillow opens as 8-bit RGB or RGBA, keeping only the high byte) are refused by their IHDR bit depth."""
    from PIL import Image, UnidentifiedImageError

    try:
        if isinstance(image, Image.Image):
            im = image
        elif isinstance(image, (str, Path, bytes, bytearray)):
            src = io.BytesIO(image) if isinstance(image, (bytes, bytearray)) else image
            im = Image.open(src, formats=["PNG", "JPEG"])
            if im.format == "PNG" and png_bit_depth(image) > 8:  # Pillow opens 16-bit RGB(A) as 8-bit modes
                raise InputError(f"image: {png_bit_depth(image)}-bit PNG is deeper than 8-bit; window it to 8-bit first")
        elif hasattr(image, "shape") and len(image.shape) == 3 and image.shape[-1] == 3:
            if str(getattr(image, "dtype", "")) != "uint8":
                raise InputError(f"image: array dtype {image.dtype} is not 8-bit (uint8); window it to 8-bit first")
            im = Image.fromarray(image)
        else:
            raise InputError(f"image: unsupported type {type(image).__name__}")
        if im.mode == "F" or im.mode.startswith("I"):
            raise InputError(f"image: mode {im.mode} is deeper than 8-bit; window it to 8-bit first")
        cap = max_pixels or image_pixel_cap()
        if im.width * im.height > cap:
            raise InputError(f"image: {im.width}x{im.height} is over {cap} pixels (MEDGEMMA_MAX_IMAGE_PIXELS)")
        return im.convert("RGB")
    except Image.DecompressionBombError as e:
        raise InputError(f"image: {e}") from None
    except UnidentifiedImageError:
        raise InputError("image: not a decodable PNG or JPEG file") from None
    except OSError as e:
        raise InputError(f"image: cannot decode ({e})") from None


def build_messages(prompt: str | None, image=None, system: str | None = None,
                   max_pixels: int | None = None) -> list[dict]:
    if not prompt or not prompt.strip():
        raise InputError("prompt: empty")
    user = [{"type": "text", "text": prompt}]
    if image is not None:
        user.append({"type": "image", "image": load_image(image, max_pixels)})
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
    return msgs + [{"role": "user", "content": user}]


def check_messages(messages: list[dict], max_pixels: int | None = None) -> list[dict]:
    """The turns the Gemma 3 chat template renders: an optional text-only system message first, then user and assistant
    turns alternating from user and ending with user. Content is a string or text/image parts, at most one image per
    request. A system message's text parts are joined (the template renders only the first part)."""
    if not isinstance(messages, list):
        raise InputError("messages: expected a list of {role, content} dicts")
    out, images = [], 0
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise InputError(f"messages[{i}]: expected a {{role, content}} dict")
        role, content = m.get("role"), m.get("content")
        if not isinstance(content, (str, list, type(None))):
            raise InputError(f"messages[{i}].content: expected a string or a list of parts")
        if role not in ("system", "user", "assistant"):
            raise InputError(f"messages: role {role!r} is not system, user or assistant")
        parts = []
        for p in [{"type": "text", "text": content}] if isinstance(content, str) else list(content or []):
            if not isinstance(p, dict):
                raise InputError(f"messages[{i}]: content part {p!r} is not a dict")
            if p.get("type") == "image":
                if role == "system":
                    raise InputError("messages[0]: a system message takes text only")
                images += 1
                parts.append({"type": "image", "image": load_image(p.get("image"), max_pixels)})
            elif p.get("type") == "text" and isinstance(p.get("text"), str):
                parts.append({"type": "text", "text": p["text"]})
            else:
                raise InputError(f"messages: unsupported content part {p.get('type')!r}")
        if role == "system":
            if i != 0:
                raise InputError(f"messages[{i}]: a system message is only allowed first")
            parts = [{"type": "text", "text": "\n\n".join(p["text"] for p in parts)}]
        else:
            turns = sum(o["role"] != "system" for o in out)
            want = "user" if turns % 2 == 0 else "assistant"
            if role != want:
                raise InputError(f"messages[{i}]: expected a {want} turn (user and assistant alternate, user first)")
        out.append({"role": role, "content": parts})
    if images > 1:
        raise InputError("messages: at most one image per request")
    if not out or out[-1]["role"] != "user":
        raise InputError("messages: the last message must be from the user")
    return out


class MedGemma:
    DEFAULT_REPO = MEDGEMMA_4B_IT.repo
    DEFAULT_REVISION = MEDGEMMA_4B_IT.revision
    MODEL_NAME = "medgemma-4b-p150"
    ENV_PREFIX = "MEDGEMMA"
    DEFAULT_PROFILE = "fast"
    DEFAULT_WARMUP = "text"  # one short text prompt, two tokens (compiles and captures decode); MEDGEMMA_WARMUP=none skips it
    DEFAULT_MAX_NEW_TOKENS = 64
    MAX_NEW_TOKENS = 1024
    MAX_SEQ_LEN = 4096  # tt prefill length (tokens, prompt + generated)
    MAX_IMAGE_PIXELS = 40_000_000  # decoded image size cap (MEDGEMMA_MAX_IMAGE_PIXELS); the model sees 896x896

    def __init__(self, *, processor, backend: str, profile: str, weights: dict, runner, close, device: dict,
                 max_image_pixels: int | None = None, decoder=None):
        self.processor, self.backend, self.profile = processor, backend, profile
        self.max_image_pixels = max_image_pixels or image_pixel_cap()
        self._weights, self._runner, self._close, self._device = weights, runner, close, device
        self._decoder = decoder
        from tt_medgemma.host.preprocess import stop_token_ids

        self.stop_ids = stop_token_ids(processor)
        self.warmup_ms: float | None = None

    # ------------------------------------------------------------------ construction
    @classmethod
    def resolve_weights(cls, model_id: str | None = None, revision: str | None = None,
                        weights_dir: str | Path | None = None) -> tuple[Path, dict]:
        local = weights_dir or _env("WEIGHTS_DIR")
        repo = model_id or active().repo
        rev = revision or getattr(spec_for_repo(repo), "revision", None) or cls.DEFAULT_REVISION
        if local:
            path = Path(local)
            if not (path / "config.json").is_file():
                raise FileNotFoundError(f"{path} is not a MedGemma snapshot (no config.json)")
            return path, {"repo": repo, "revision": rev, "local_dir": str(path)}
        from huggingface_hub import constants, snapshot_download

        # offline, huggingface_hub 1.33 still lists the tree of a commit-hash revision unless told local files only
        path = snapshot_download(repo, revision=rev, allow_patterns=list(ALLOW_PATTERNS),
                                 local_files_only=constants.HF_HUB_OFFLINE)
        return Path(path), {"repo": repo, "revision": rev}

    @classmethod
    def from_pretrained(cls, model_id: str | None = None, *, revision: str | None = None, profile: str | None = None,
                        backend: str | None = None, device_id: int | None = None, weights_dir: str | Path | None = None,
                        warmup: bool | None = None) -> "MedGemma":
        profile = profile or _env("PROFILE", cls.DEFAULT_PROFILE)
        backend = backend or _env("BACKEND", "tt")
        device_id = int(device_id if device_id is not None else os.environ.get("TT_DEVICE_ID") or 0)
        if profile not in PROFILES:
            raise ValueError(f"profile {profile!r}: expected one of {PROFILES}")
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r}: expected one of {BACKENDS}")
        if device_id != 0:
            raise ValueError("one chip per process: select it with TT_METAL_VISIBLE_DEVICES, device_id stays 0")
        max_image_pixels = image_pixel_cap()
        if warmup is None:
            warmup = (_env("WARMUP", cls.DEFAULT_WARMUP) != "none")
        path, weights = cls.resolve_weights(model_id, revision, weights_dir)
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(path)
        if backend == "tt":
            from tt_medgemma.tt.backend import TTSession

            session = TTSession(profile, weights_dir=path)
            runner = session.generate
            close, decoder = session.close, session.decoder
            device = {"backend": "tt", "arch": "blackhole", "mesh_shape": "1x1", "dispatch": session.dispatch,
                      "grid": "x".join(map(str, session.grid)), "device_id": 0,
                      "simulator": bool(os.environ.get("TT_METAL_SIMULATOR"))}
        else:
            import torch
            from transformers import Gemma3ForConditionalGeneration

            from tt_medgemma.reference.model import set_deterministic

            set_deterministic(int(_env("TORCH_THREADS", "0")) or None)
            ref = Gemma3ForConditionalGeneration.from_pretrained(path, dtype=torch.float32,
                                                                 attn_implementation="eager").eval()

            @torch.inference_mode()
            def runner(batch, max_new_tokens, stops):
                out = ref.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=sorted(stops),
                                   pad_token_id=processor.tokenizer.pad_token_id)
                return out[0, batch["input_ids"].shape[1]:].tolist()

            close, decoder = (lambda: None), None
            device = {"backend": "cpu_fp32", "device": "cpu", "torch_threads": torch.get_num_threads()}
        try:
            model = cls(processor=processor, backend=backend, profile=profile, weights=weights, runner=runner,
                        close=close, device=device, max_image_pixels=max_image_pixels, decoder=decoder)
            if warmup:
                t0 = time.perf_counter()
                model("Warm-up.", max_new_tokens=2)
                model.warmup_ms = (time.perf_counter() - t0) * 1e3
        except BaseException:
            close()
            raise
        return model

    # ------------------------------------------------------------------ calls
    def __call__(self, prompt: str | None = None, image=None, *, system: str | None = None,
                 messages: list[dict] | None = None, max_new_tokens: int | None = None) -> MedGemmaOutput:
        from tt_medgemma.host.postprocess import decode
        from tt_medgemma.host.preprocess import encode

        t0 = time.perf_counter()
        n = self.DEFAULT_MAX_NEW_TOKENS if max_new_tokens is None else int(max_new_tokens)
        if not 1 <= n <= self.MAX_NEW_TOKENS:
            raise InputError(f"max_new_tokens {n}: expected 1..{self.MAX_NEW_TOKENS}")
        cap = self.max_image_pixels
        msgs = check_messages(messages, cap) if messages is not None else build_messages(prompt, image, system, cap)
        batch = dict(encode(self.processor, msgs))
        prompt_tokens = int(batch["input_ids"].shape[1])
        if prompt_tokens + n > self.MAX_SEQ_LEN:
            raise InputError(f"prompt of {prompt_tokens} tokens + max_new_tokens {n} exceeds {self.MAX_SEQ_LEN}")
        t1 = time.perf_counter()
        ids = self._runner(batch, n, set(self.stop_ids))
        t2 = time.perf_counter()
        stopped = bool(ids) and ids[-1] in self.stop_ids
        out = MedGemmaOutput(text=decode(self.processor, ids), token_ids=ids, finish_reason="stop" if stopped else "length",
                             prompt_tokens=prompt_tokens, backend=self.backend, profile=self.profile,
                             weights=f"{self._weights['repo']}@{self._weights['revision']}")
        t3 = time.perf_counter()
        out.timing_ms = {"preprocess": round((t1 - t0) * 1e3, 3), "generate": round((t2 - t1) * 1e3, 3),
                         "postprocess": round((t3 - t2) * 1e3, 3), "model_total": round((t3 - t0) * 1e3, 3)}
        return out

    @property
    def device_info(self) -> dict[str, Any]:
        """What the device was opened with; `decode_trace` is the decoder's state now (a failed capture turns it off)."""
        if self._decoder is None:
            return dict(self._device)
        return {**self._device, "decode_trace": self._decoder.trace_enabled}

    @property
    def info(self) -> dict[str, Any]:
        if self.backend == "tt":
            from tt_medgemma.tt.profiles import PROFILES as ROWS

            precision = asdict(ROWS[self.profile])
        else:
            precision = {"name": "cpu_fp32", "weights": "float32", "attention": "eager"}
        return {"model": self.MODEL_NAME, "version": __version__, "backend": self.backend, "profile": self.profile,
                "precision": precision, "weights": dict(self._weights), "warmup_ms": self.warmup_ms,
                "max_new_tokens": self.MAX_NEW_TOKENS, "max_seq_len": self.MAX_SEQ_LEN,
                "stop_token_ids": list(self.stop_ids), "source": {"repo": PACKAGE_REPO, "license": "Apache-2.0"}}

    def close(self) -> None:
        if self._close is not None:
            self._close()
            self._close = None

    def __enter__(self) -> "MedGemma":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False
