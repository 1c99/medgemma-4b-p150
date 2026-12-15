"""Pinned upstream weights. Mirrors the `weights:` block of tt-model.yaml; nothing is rehosted.

Two MedGemma checkpoints share one architecture (ARCH_4B) and one TTNN implementation. MEDGEMMA_MODEL picks the
active one (`active()`, default medgemma-4b-it) for every script, test and server in the process: weights,
goldens, gate files and fp32 references all follow it (`per_model`)."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WeightsSpec:
    key: str
    repo: str
    revision: str
    gated: bool
    standin: bool
    allow_patterns: tuple[str, ...] = ("*.json", "*.safetensors", "tokenizer.model", "chat_template.jinja")

    @property
    def hf_cache_dir(self) -> str:
        return f"models--{self.repo.replace('/', '--')}/snapshots/{self.revision}"

    @property
    def label(self) -> str:
        return f"STAND-IN ({self.repo}@{self.revision[:8]}), NOT MedGemma" if self.standin else f"{self.repo}@{self.revision[:8]}"


MEDGEMMA_4B_IT = WeightsSpec(
    key="medgemma-4b-it",
    repo="google/medgemma-4b-it",
    revision="290cda5eeccbee130f987c4ad74a59ae6f196408",
    gated=True,
    standin=False,
)

MEDGEMMA_1_5_4B_IT = WeightsSpec(
    key="medgemma-1.5-4b-it",
    repo="google/medgemma-1.5-4b-it",
    revision="91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b",
    gated=True,
    standin=False,
)

STANDIN_TINY = WeightsSpec(
    key="standin-tiny",
    repo="hf-internal-testing/tiny-random-Gemma3ForConditionalGeneration",
    revision="a4faf7f705b157323cb49704444a21c1797f0232",
    gated=False,
    standin=True,
)

SPECS = {s.key: s for s in (MEDGEMMA_4B_IT, MEDGEMMA_1_5_4B_IT, STANDIN_TINY)}
MODELS = {s.key: s for s in (MEDGEMMA_4B_IT, MEDGEMMA_1_5_4B_IT)}
MODEL_ENV = "MEDGEMMA_MODEL"


def active(env=None) -> WeightsSpec:
    key = (os.environ if env is None else env).get(MODEL_ENV) or MEDGEMMA_4B_IT.key
    if key not in MODELS:
        raise ValueError(f"{MODEL_ENV}={key!r}: expected one of {sorted(MODELS)}")
    return MODELS[key]


def spec_for_repo(repo: str) -> WeightsSpec | None:
    return next((s for s in MODELS.values() if s.repo == repo), None)


def per_model(path: Path, spec: WeightsSpec | None = None) -> Path:
    """MedGemma-4B keeps the paths it shipped with; another checkpoint's file sits in a <key>/ directory beside it."""
    spec = spec or active()
    return path if spec is MEDGEMMA_4B_IT else path.parent / spec.key / path.name

PARAM_COUNT_4B = 4_300_079_472

_LAYER_TYPES_4B = (["sliding_attention"] * 5 + ["full_attention"]) * 5 + ["sliding_attention"] * 4

ARCH_4B = dict(
    text_config=dict(
        vocab_size=262208,
        hidden_size=2560,
        intermediate_size=10240,
        num_hidden_layers=34,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=256,
        sliding_window=1024,
        query_pre_attn_scalar=256,
        layer_types=_LAYER_TYPES_4B,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1000000.0},
        },
    ),
    vision_config=dict(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        image_size=896,
        patch_size=14,
        vision_use_head=False,
    ),
    mm_tokens_per_image=256,
)
"""Gemma3-4B architecture, reconstructed so shape and speed work runs without the gated weights.
Its parameter count equals the HF API's published safetensors total (PARAM_COUNT_4B). Every field,
rope included, is checked against the pinned config.json by
tests/test_reference.py::test_arch_4b_matches_real_config_when_access_granted."""
