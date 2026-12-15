"""Stage metrics against the fp32 goldens, and golden loading. Host-only (torch), no ttnn."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from tt_medgemma.tt.runtime import DATA
from tt_medgemma.weights import active

GOLDENS = Path(__file__).resolve().parents[1] / "tests" / "goldens" / active().key  # manifest.json only
# The tensors are HAI-DEF model derivatives (331 MB) and never ship; code/scripts/make_goldens.py writes them here.
TENSORS = Path(os.environ.get("TT_MEDGEMMA_GOLDENS") or DATA / "goldens") / active().key


@dataclass(frozen=True)
class StageMetric:
    stage: str
    pcc: float
    max_abs: float
    nrmse: float  # ||a-b|| / ||b||, golden in the denominator
    golden_absmax: float
    rows: str = "all"

    def row(self) -> dict:
        return asdict(self)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson over the flattened tensors. A constant side returns nan rather than tt-metal's 0 (#59488),
    so a constant output can never pass a gate by accident; nrmse and max_abs carry those cases."""
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a @ b) / den) if den > 0 else float("nan")


def metric(stage: str, got: torch.Tensor, golden: torch.Tensor, rows: str = "all") -> StageMetric:
    got, golden = got.float().reshape(golden.shape), golden.float()
    diff = got - golden
    return StageMetric(stage, pcc(got, golden), float(diff.abs().max()), float(diff.norm() / golden.norm()),
                       float(golden.abs().max()), rows)


def manifest() -> dict:
    return json.loads((GOLDENS / "manifest.json").read_text())


def golden_path(sample: str, stage: str) -> Path:
    return TENSORS / manifest()["samples"][sample][stage]["path"].split("/", 1)[1]


def golden(sample: str, stage: str) -> torch.Tensor:
    return torch.load(golden_path(sample, stage), weights_only=True)


def reference(sample: str, ref: Path | None):
    """stage -> tensor: from the fp32 reference file `ref` (keys are golden stage names) when it has the stage,
    else from the goldens. Lets a sample without decode goldens be scored against an fp32 CPU run."""
    extra = torch.load(ref, weights_only=True) if ref else {}
    return lambda stage: extra[stage] if stage in extra else golden(sample, stage)


def with_image_features(embeds: torch.Tensor, token_type_ids: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
    """[1,S,dim] prompt embeddings with the image rows (token_type_ids == 1) replaced, in order, by `feats`."""
    is_image = token_type_ids[0] == 1
    rows = feats.reshape(-1, embeds.shape[-1]).to(embeds.dtype)
    if rows.shape[0] != int(is_image.sum()):
        raise ValueError(f"{rows.shape[0]} feature rows for {int(is_image.sum())} image tokens")
    out = embeds.clone()
    out[0, is_image] = rows
    return out


def logits_event(ref: torch.Tensor, got: torch.Tensor, k: int = 5) -> dict:
    """Top-k agreement of one logits row, plus the reference top-1's margin over the best other token in each row."""
    top_ref, top_tt = ref.topk(k).indices.tolist(), got.topk(k).indices.tolist()

    def margin(row: torch.Tensor) -> float:
        others = row.clone()
        others[top_ref[0]] = float("-inf")
        return float(row[top_ref[0]] - others.max())

    return {"top1_ref": top_ref[0], "top1_tt": top_tt[0], "top1_agree": top_ref[0] == top_tt[0],
            "top5_overlap": len(set(top_ref) & set(top_tt)), "top5_ref": top_ref, "top5_tt": top_tt,
            "ref_top1_margin_ref": margin(ref.float()), "ref_top1_margin_tt": margin(got.float())}


def stages(sample: str) -> list[str]:
    return list(manifest()["samples"][sample])


class ChainCheckpoint:
    """Host copy of a chain run's latest stage output, so a killed multi-hour sim chain resumes where it stopped.
    The residual stream is bf16 on device and host copies are exact fp32 casts of it, so a resumed chain feeds
    the next layer the same values the uninterrupted chain would."""

    def __init__(self, path: Path | None):
        self.path = path

    def load(self) -> dict | None:
        return torch.load(self.path, weights_only=True) if self.path and self.path.exists() else None

    def save(self, stage: str, next_layer: int, x: torch.Tensor):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            torch.save({"stage": stage, "next_layer": next_layer, "x": x}, tmp)
            tmp.replace(self.path)

    def clear(self):
        if self.path and self.path.exists():
            self.path.unlink()
