"""Measure fp32/bf16 CPU throughput of the full-size 4B architecture (random weights) to size eval N.

Speed does not depend on weight values, so this is valid while the real weights are gated.
Writes eval/throughput_cpu_<dtype>.json.
"""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402

from tt_medgemma.host.prompts import vqa_messages, medqa_messages  # noqa: E402
from tt_medgemma.reference.model import DTYPES, load_processor, random_4b  # noqa: E402
from tt_medgemma.weights import STANDIN_TINY  # noqa: E402
from PIL import Image  # noqa: E402


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


@torch.inference_mode()
def probe(model, inputs, decode_steps):
    vis = [timed(lambda: model.model.get_image_features(inputs["pixel_values"]))[1] for _ in range(2)] if "pixel_values" in inputs else []
    prefill_times, out = [], None
    for _ in range(2):
        out, dt = timed(lambda: model(**inputs, use_cache=True))
        prefill_times.append(dt)
    past, tok = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    mask = inputs["attention_mask"]
    step_times = []
    for _ in range(decode_steps):
        mask = torch.cat([mask, torch.ones_like(tok)], dim=1)
        o, dt = timed(lambda: model(input_ids=tok, attention_mask=mask, past_key_values=past, use_cache=True))
        past, tok = o.past_key_values, o.logits[:, -1].argmax(-1, keepdim=True)
        step_times.append(dt)
    steady = step_times[2:]
    return {
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "vision_s": vis,
        "prefill_s": prefill_times,
        "decode_step_s_median": statistics.median(steady),
        "decode_step_s_min": min(steady),
        "decode_step_s_max": max(steady),
        "decode_tokens_per_s": 1.0 / statistics.median(steady),
        "decode_steps_measured": len(steady),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=sorted(DTYPES), default="cpu_fp32")
    ap.add_argument("--decode-steps", type=int, default=34)
    ap.add_argument("--threads", type=int, default=0, help="0 keeps torch default")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    processor = load_processor(STANDIN_TINY)
    t0 = time.perf_counter()
    model = random_4b(DTYPES[args.backend])
    build_s = time.perf_counter() - t0
    image = Image.open(ROOT / "code/tt_medgemma/samples" / "vqa_rad_test_0000.png").convert("RGB")

    def enc(msgs):
        return processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")

    vqa = enc(vqa_messages(image, "is there evidence of an aortic aneurysm?"))
    vqa["pixel_values"] = vqa["pixel_values"].to(DTYPES[args.backend])
    medqa = enc(medqa_messages("A 45-year-old man presents with chest pain radiating to the left arm for 2 hours. " * 6,
                               {"A": "Aspirin", "B": "Warfarin", "C": "Heparin", "D": "Observation"}))
    result = {
        "what": "full-size Gemma3-4B architecture, RANDOM weights (shape/speed only)",
        "backend": args.backend,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "machine": platform.platform(),
        "processor": STANDIN_TINY.label,
        "model_build_s": build_s,
        "vqa_image_prompt": probe(model, vqa, args.decode_steps),
        "medqa_text_prompt": probe(model, medqa, args.decode_steps),
    }
    out = ROOT / "eval" / f"throughput_{args.backend}_t{torch.get_num_threads()}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
