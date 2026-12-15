"""Stage breakdown of warm calls through the Python API: preprocess (processor, chat template), generate (device),
postprocess (detokenize) and end to end, p50 / p99 over --iters calls of a shipped sample.

    python code/scripts/bench.py --host-only                         # host stages only, no model weights loaded
    python code/scripts/bench.py --backend tt --profile fast --sample text --max-new-tokens 1 --iters 5
    python code/scripts/bench.py --backend cpu_fp32 --sample image --iters 3

On the ttsim simulator (TT_METAL_SIMULATOR set) the output is labelled `simulator` and its times are not hardware
latency; the model card never quotes them.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

SAMPLES = ROOT / "code" / "tt_medgemma" / "samples"
STEMS = {"image": "vqa_rad_test_0000", "text": "text_question"}


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))], 3)


def summary(samples: dict) -> dict:
    return {k: {"p50": pct(v, 50), "p99": pct(v, 99), "n": len(v)} for k, v in samples.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", default="fast", choices=["fast", "accurate"])
    ap.add_argument("--sample", default="text", choices=sorted(STEMS))
    ap.add_argument("--max-new-tokens", type=int, default=1)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--host-only", action="store_true", help="time the host stages only (processor, detokenize)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    from tt_medgemma.api import MedGemma, build_messages
    from tt_medgemma.host.postprocess import decode
    from tt_medgemma.host.preprocess import encode

    spec = json.loads((SAMPLES / f"{STEMS[a.sample]}.request.json").read_text())
    image = SAMPLES / spec["image_file"] if spec.get("image_file") else None
    label = "simulator" if os.environ.get("TT_METAL_SIMULATOR") else ("host" if a.host_only or a.backend == "cpu_fp32" else "device")
    if label == "simulator":
        print("simulator: timings are not hardware latency")
    stages = {}
    if a.host_only:
        from transformers import AutoProcessor

        path, _ = MedGemma.resolve_weights()
        processor = AutoProcessor.from_pretrained(path)
        ref = json.loads((SAMPLES / f"{STEMS[a.sample]}.reference.json").read_text())
        for _ in range(a.iters):
            t0 = time.perf_counter()
            encode(processor, build_messages(spec["prompt"], image, spec.get("system")))
            t1 = time.perf_counter()
            decode(processor, ref["token_ids"])
            t2 = time.perf_counter()
            stages.setdefault("preprocess", []).append((t1 - t0) * 1e3)
            stages.setdefault("postprocess", []).append((t2 - t1) * 1e3)
    else:
        with MedGemma.from_pretrained(backend=a.backend, profile=a.profile) as model:
            for _ in range(a.iters):
                t0 = time.perf_counter()
                out = model(spec["prompt"], image=image, system=spec.get("system"), max_new_tokens=a.max_new_tokens)
                e2e = (time.perf_counter() - t0) * 1e3
                for k in ("preprocess", "generate", "postprocess"):
                    stages.setdefault(k, []).append(out.timing_ms[k])
                stages.setdefault("e2e", []).append(e2e)
    result = {"label": label, "backend": None if a.host_only else a.backend, "profile": a.profile,
              "sample": STEMS[a.sample], "max_new_tokens": a.max_new_tokens, "iters": a.iters,
              "stages_ms": summary(stages)}
    print(json.dumps(result, indent=1))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
