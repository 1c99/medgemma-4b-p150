"""Task-metric eval: VQA-RAD (closed accuracy, open EM/token-F1) and MedQA 4-option accuracy.

Splits are fixed by seed and committed in eval/splits.json. The held-out split is never used to choose
device precision; only --split gate feeds that decision.

A new backend (e.g. 'tt') plugs in by adding one factory to BACKENDS that returns a Backend.
"""

import argparse
import io
import json
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from tt_medgemma.host import postprocess as post  # noqa: E402
from tt_medgemma.host.preprocess import encode, stop_token_ids  # noqa: E402
from tt_medgemma.host.prompts import medqa_messages, vqa_messages  # noqa: E402
from tt_medgemma.reference.model import load_processor, load_reference  # noqa: E402
from tt_medgemma.tt.runtime import DATA  # noqa: E402
from tt_medgemma.weights import SPECS, WeightsSpec, active, per_model  # noqa: E402

SPLIT_SEED = 20261021
SPLIT_SIZE = 100
MEDQA_LETTERS = "ABCD"
MEDQA_ANSWER_PREFIX = "Final Answer: ("


@dataclass
class Backend:
    """What every backend must provide. Inputs are the host-encoded BatchFeature from host/preprocess.py."""
    name: str
    generate: Callable  # (batch, max_new_tokens) -> list[int] new token ids, greedy
    next_token_logits: Callable  # (batch) -> fp32 tensor [vocab] for the position after the prompt
    pixel_dtype: torch.dtype


def hf_backend(dtype: torch.dtype, spec: WeightsSpec, processor, causal_image_mask: bool = False, device: str = "cpu") -> Backend:
    """causal_image_mask=True drops token_type_ids, so image tokens attend causally as in the current TT prefill.
    device="mps" is exploration only (Apple GPU numerics); the golden is always cpu_fp32."""
    model = load_reference(spec, dtype).to(device)
    stops = stop_token_ids(processor)

    @torch.inference_mode()
    def generate(batch, max_new_tokens):
        batch = {k: v.to(device) for k, v in batch.items() if not (causal_image_mask and k == "token_type_ids")}
        out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=stops,
                             pad_token_id=processor.tokenizer.pad_token_id)
        return out[0, batch["input_ids"].shape[1]:].tolist()

    @torch.inference_mode()
    def next_token_logits(batch):
        return model(**{k: v.to(device) for k, v in batch.items()}).logits[0, -1].float().cpu()

    name = f"{device}_{'fp32' if dtype == torch.float32 else 'bf16'}" + ("_causalimg" if causal_image_mask else "")
    return Backend(name, generate, next_token_logits, dtype)


def tt_backend(spec: WeightsSpec, processor, profile: str = "fast", vision_features: str | None = None) -> Backend:
    """TTNN on a p150 (or ttsim). Precision comes from tt_medgemma/tt/profiles.py, chosen on the gate split only.
    vision_features "<golden sample>:<file.pt>" reuses a device mm_projector output saved by run_vision_stages.py
    --save-features for that sample's pixels; any other image is refused (a vision tower is ~7 sim hours)."""
    assert not spec.standin, "the tt backend runs the real MedGemma weights"
    assert spec == active(), f"the tt backend runs the MEDGEMMA_MODEL checkpoint ({active().key}); set MEDGEMMA_MODEL={spec.key}"
    from tt_medgemma.tt.backend import TTSession

    pinned = None
    if vision_features:
        from tt_medgemma.tt.compare import golden

        sample, path = vision_features.split(":", 1)
        pinned = (golden(sample, "input.pixel_values").float(), torch.load(path, weights_only=True).float())
    session = TTSession(profile, pinned)
    stops = set(stop_token_ids(processor))
    return Backend(f"tt_{profile}", lambda batch, n: session.generate(batch, n, stops), session.next_token_logits,
                   torch.float32)


BACKENDS: dict[str, Callable[[WeightsSpec, object], Backend]] = {
    "cpu_fp32": partial(hf_backend, torch.float32),
    "cpu_bf16": partial(hf_backend, torch.bfloat16),
    "cpu_fp32_causalimg": partial(hf_backend, torch.float32, causal_image_mask=True),
    "mps_bf16": partial(hf_backend, torch.bfloat16, device="mps"),
    "tt": tt_backend,
}
RESULT_NAMES = {"cpu_fp32": "results_fp32_cpu.json", "cpu_bf16": "results_bf16_cpu.json",
                "cpu_fp32_causalimg": "results_fp32_cpu_causalimg.json", "mps_bf16": "results_bf16_mps.json"}


def vqa_rad_rows() -> pd.DataFrame:
    return pd.read_parquet(DATA / "vqa-rad/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet")


def medqa_rows() -> pd.DataFrame:
    return pd.read_parquet(DATA / "medqa/data/test-00000-of-00001.parquet")


TASK_ROWS = {"vqa_rad": vqa_rad_rows, "medqa": medqa_rows}


def make_splits() -> dict:
    splits = {"seed": SPLIT_SEED, "size": SPLIT_SIZE}
    for task, rows in TASK_ROWS.items():
        n = len(rows())
        perm = np.random.default_rng(SPLIT_SEED).permutation(n).tolist()
        splits[task] = {"population": n, "gate": perm[:SPLIT_SIZE], "heldout": perm[SPLIT_SIZE:2 * SPLIT_SIZE]}
    return splits


def load_splits() -> dict:
    path = ROOT / "eval" / "splits.json"
    fresh = make_splits()
    if path.exists():
        assert json.loads(path.read_text()) == fresh, "eval/splits.json no longer matches its seed; splits must stay frozen"
    else:
        path.write_text(json.dumps(fresh, indent=1) + "\n")
    return fresh


def run_vqa_rad(backend: Backend, processor, indices, max_new_tokens):
    rows = vqa_rad_rows()
    items = []
    for i in indices:
        r = rows.iloc[i]
        image = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        t = time.perf_counter()
        ids = backend.generate(encode(processor, vqa_messages(image, r["question"]), backend.pixel_dtype), max_new_tokens)
        text = post.decode(processor, ids)
        item = {"row": int(i), "question": r["question"], "gold": r["answer"], "pred": text, "token_ids": list(ids),
                "s": time.perf_counter() - t}
        if post.is_closed(r["answer"]):
            item |= {"kind": "closed", "correct": float(post.closed_prediction(text) == post.normalize_answer(r["answer"]))}
        else:
            item |= {"kind": "open", "em": post.exact_match(text, r["answer"]), "f1": post.token_f1(text, r["answer"])}
        items.append(item)
        print(f"vqa_rad row={i} {item['kind']} gold={r['answer']!r} pred={text!r}", flush=True)
    closed = [x["correct"] for x in items if x["kind"] == "closed"]
    opened = [x for x in items if x["kind"] == "open"]
    metrics = {
        "closed_accuracy": float(np.mean(closed)) if closed else None, "n_closed": len(closed),
        "open_exact_match": float(np.mean([x["em"] for x in opened])) if opened else None,
        "open_token_f1": float(np.mean([x["f1"] for x in opened])) if opened else None, "n_open": len(opened),
    }
    return metrics, items


def medqa_letter_batch(processor, question, options):
    text = processor.apply_chat_template(medqa_messages(question, options), tokenize=False, add_generation_prompt=True)
    return processor.tokenizer(text + MEDQA_ANSWER_PREFIX, add_special_tokens=False, return_tensors="pt")


def letter_token_ids(processor) -> list[int]:
    ids = [processor.tokenizer.encode(c, add_special_tokens=False) for c in MEDQA_LETTERS]
    assert all(len(x) == 1 for x in ids), f"option letters must be single tokens: {ids}"
    return [x[0] for x in ids]


def run_medqa(backend: Backend, processor, indices, mode, max_new_tokens):
    """mode=letter: greedy over the 4 option letters after the forced prefix 'Final Answer: ('.
    mode=generate: unconstrained greedy decode with the official notebook prompt and answer parser."""
    rows = medqa_rows()
    letters = letter_token_ids(processor)
    items = []
    for i in indices:
        d = rows.iloc[i]["data"]
        q, opts, gold = d["Question"], {k: d["Options"][k] for k in MEDQA_LETTERS}, d["Correct Option"]
        t = time.perf_counter()
        if mode == "letter":
            logits = backend.next_token_logits(medqa_letter_batch(processor, q, opts))[letters]
            pred, extra = MEDQA_LETTERS[int(logits.argmax())], {"letter_logits": logits.tolist()}
        else:
            ids = backend.generate(encode(processor, medqa_messages(q, opts)), max_new_tokens)
            text = post.decode(processor, ids)
            pred, extra = post.extract_medqa_answer(text), {"text": text, "token_ids": list(ids),
                                                            "truncated": len(ids) >= max_new_tokens}
        items.append({"row": int(i), "gold": gold, "pred": pred, "correct": float(pred == gold), "s": time.perf_counter() - t, **extra})
        print(f"medqa row={i} gold={gold} pred={pred}", flush=True)
    metrics = {"accuracy": float(np.mean([x["correct"] for x in items])), "n": len(items), "mode": mode,
               "unparsed": sum(x["pred"] is None for x in items)}
    if mode == "generate":
        metrics["truncated"] = sum(x["truncated"] for x in items)
    return metrics, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="cpu_fp32")
    ap.add_argument("--model", choices=sorted(SPECS), default=active().key)
    ap.add_argument("--split", choices=["gate", "heldout", "both"], default="gate")
    ap.add_argument("--tasks", default="vqa_rad,medqa")
    ap.add_argument("--limit", type=int, default=0, help="first K items per split, for smoke runs only")
    ap.add_argument("--rows", help="comma-separated dataset rows to run instead, each a member of the split")
    ap.add_argument("--medqa-mode", choices=["letter", "generate"], default="letter")
    ap.add_argument("--vqa-max-new-tokens", type=int, default=16)
    ap.add_argument("--medqa-max-new-tokens", type=int, default=512)
    ap.add_argument("--tt-profile", default="fast", help="--backend tt only: a row of tt_medgemma/tt/profiles.py")
    ap.add_argument("--tt-vision-features", help="--backend tt only: <golden sample>:<device mm_projector .pt>")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    spec = SPECS[args.model]
    processor = load_processor(spec)
    splits = load_splits()
    t0 = time.perf_counter()
    tt_kw = {"profile": args.tt_profile, "vision_features": args.tt_vision_features}
    backend = BACKENDS[args.backend](spec, processor, **(tt_kw if args.backend == "tt" else {}))
    load_s = time.perf_counter() - t0

    results = {"model": spec.label, "repo": spec.repo, "revision": spec.revision, "standin": spec.standin,
               "backend": backend.name, "torch": torch.__version__, "threads": torch.get_num_threads(),
               "command": " ".join(sys.argv), "split_seed": SPLIT_SEED, "load_s": load_s, "splits": {}}
    for split in (["gate", "heldout"] if args.split == "both" else [args.split]):
        results["splits"][split] = {}
        for task in args.tasks.split(","):
            idx = splits[task][split][: args.limit or None]
            if args.rows:
                idx = [int(x) for x in args.rows.split(",")]
                assert set(idx) <= set(splits[task][split]), f"--rows {idx} not all in the {split} split of {task}"
            t = time.perf_counter()
            if task == "vqa_rad":
                metrics, items = run_vqa_rad(backend, processor, idx, args.vqa_max_new_tokens)
            else:
                metrics, items = run_medqa(backend, processor, idx, args.medqa_mode, args.medqa_max_new_tokens)
            results["splits"][split][task] = {"metrics": metrics, "wall_s": time.perf_counter() - t, "items": items}
            print(json.dumps({split: {task: metrics}}), flush=True)

    name = RESULT_NAMES.get(args.backend, f"results_{backend.name}.json")
    out = args.out or (ROOT / "eval" / "standin" / name if spec.standin else per_model(ROOT / "eval" / name, spec))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
