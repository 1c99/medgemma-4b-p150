"""Dump per-stage fp32 CPU golden tensors for 3 fixed prompts plus greedy per-step decode logits.

Layout: code/tt_medgemma/tests/goldens/<model>/<sample>/{small,large}/<stage>.pt
Tensors over 5 MB go to large/ (gitignored); manifest.json records sha256/shape/stats for all of them.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from tt_medgemma.host.preprocess import encode  # noqa: E402
from tt_medgemma.host.prompts import describe_messages, medqa_messages, vqa_messages  # noqa: E402
from tt_medgemma.reference.goldens import DECODE_STEPS, capture, write  # noqa: E402
from tt_medgemma.reference.model import load_processor, load_reference  # noqa: E402
from tt_medgemma.tt.runtime import DATA  # noqa: E402
from tt_medgemma.weights import SPECS, active  # noqa: E402

GOLDENS = ROOT / "code" / "tt_medgemma" / "tests" / "goldens"  # manifest.json per model (committed)
TENSORS = DATA / "goldens"  # the tensors (local only)
SAMPLES = ROOT / "code" / "tt_medgemma" / "samples"
TRACK_LIMIT = 5 * 1024 * 1024


def samples():
    vqa = json.loads((SAMPLES / "samples.json").read_text())["vqa_rad_test_0000.png"]
    medqa = pd.read_parquet(DATA / "medqa/data/test-00000-of-00001.parquet").iloc[0]["data"]
    return {
        "vqa_rad_test_0000": vqa_messages(Image.open(SAMPLES / "vqa_rad_test_0000.png").convert("RGB"), vqa["question"]),
        "cxr_describe": describe_messages(Image.open(SAMPLES / "chest_xray_pa_3-8-2010.png").convert("RGB")),
        "medqa_test_0000_text": medqa_messages(medqa["Question"], {k: medqa["Options"][k] for k in "ABCD"}),
    }


REDISTRIBUTABLE = {"vqa_rad_test_0000": "vqa_rad_test_0000.png", "cxr_describe": "chest_xray_pa_3-8-2010.png"}


def write_sample_reference(spec, processor, name, messages, captured):
    top = captured["prefill.logits_last"].topk(5)
    ref = {
        "model": spec.label, "repo": spec.repo, "revision": spec.revision, "standin": spec.standin,
        "backend": "cpu_fp32", "input_image": REDISTRIBUTABLE[name],
        "prompt": [{"role": m["role"], "text": [c["text"] for c in m["content"] if c["type"] == "text"]} for m in messages],
        "greedy_token_ids": captured["decode.greedy_tokens"].tolist(),
        "greedy_text": processor.decode(captured["decode.greedy_tokens"].tolist(), skip_special_tokens=True),
        "prefill_last_top5": {"ids": top.indices.tolist(), "logits": top.values.tolist(),
                              "tokens": [processor.tokenizer.convert_ids_to_tokens(i) for i in top.indices.tolist()]},
    }
    (SAMPLES / f"{name}.{spec.key}.reference.json").write_text(json.dumps(ref, indent=1, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(SPECS), default=active().key)
    args = ap.parse_args()
    spec = SPECS[args.model]
    processor = load_processor(spec)
    model = load_reference(spec, torch.float32)
    manifest = {"model": spec.label, "repo": spec.repo, "revision": spec.revision, "standin": spec.standin,
                "dtype": "float32", "device": "cpu", "attn_implementation": "eager", "torch": torch.__version__,
                "decode_steps": DECODE_STEPS, "samples": {}}
    for name, messages in samples().items():
        batch = encode(processor, messages)
        captured = capture(model, batch)
        manifest["samples"][name] = write(TENSORS / spec.key / name, TENSORS, batch, captured, TRACK_LIMIT)
        if name in REDISTRIBUTABLE:
            write_sample_reference(spec, processor, name, messages, captured)
        entries = manifest["samples"][name]
        print(name, len(entries), "tensors,", sum(e["bytes"] for e in entries.values()) / 1e6, "MB")
    out = GOLDENS / spec.key / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
