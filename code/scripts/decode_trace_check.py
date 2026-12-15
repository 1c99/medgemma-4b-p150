#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Traced decode against untraced decode on the device, one TTSession, the shipped sample prompts in serving order.

For each request: prefill, then --steps untraced greedy decode steps; prefill again, then the same tokens fed to the
traced decode (teacher-forced on the untraced tokens, so every step compares the same history). Each step writes a
row with the max abs difference, the bitwise-equal flag (fp32 bits compared as int32), PCC, both top-1s and whether
the traced step replayed the trace: a step that captures runs eagerly and is not a replay. Each request writes a
summary with whether the traced pass captured a new trace or replayed the one already live. The request order makes
the trace outlive a request (text, text again), see a vision tower build and new prefill lengths (image prompts), and
a long prompt.
A last section times the traced step's parts: replay to device completion, logits readback, and the whole step.
Exit 1 unless every step is bitwise equal, every top-1 agrees and at least one step replayed. --out is rewritten.

    python code/scripts/decode_trace_check.py --profile fast --out packaging/evidence/p150/trace/decode_trace_fast.jsonl
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))
SAMPLES = REPO / "code" / "tt_medgemma" / "samples"
ORDER = ("text_question", "text_question", "vqa_rad_test_0000", "cxr_describe", "text_long", "text_question")


def pcc(a, b) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype == torch.float32 and a.shape == b.shape and torch.equal(a.view(torch.int32),
                                                                                     b.view(torch.int32))


def summary(steps: list[dict]) -> dict:
    replayed = [r for r in steps if r["replayed"]]
    out = {"replayed_steps": len(replayed), "replayed_bitwise_equal": sum(r["bitwise_equal"] for r in replayed),
           "eager_steps": len(steps) - len(replayed), "all_bitwise_equal": all(r["bitwise_equal"] for r in steps),
           "all_top1_agree": all(r["top1_untraced"] == r["top1_traced"] for r in steps)}
    out["ok"] = bool(replayed) and out["all_bitwise_equal"] and out["all_top1_agree"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["fast", "accurate"], required=True)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--timing-steps", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn
    from transformers import AutoProcessor

    from tt_medgemma.api import MedGemma, build_messages
    from tt_medgemma.host.preprocess import encode
    from tt_medgemma.tt.backend import TTSession
    from tt_medgemma.tt.runtime import check_tt_metal_pin
    from tt_medgemma.weights import active

    sha = check_tt_metal_pin()
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    path, _ = MedGemma.resolve_weights()
    processor = AutoProcessor.from_pretrained(path)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    log = a.out.open("w")

    def emit(rec):
        rec = {"profile": a.profile, "model": active().key, "tt_metal": sha[:8], "git_head": head, **rec}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    def batch_of(stem):
        spec = json.loads((SAMPLES / f"{stem}.request.json").read_text())
        image = SAMPLES / spec["image_file"] if spec.get("image_file") else None
        return dict(encode(processor, build_messages(spec["prompt"], image, spec.get("system"))))

    s = TTSession(a.profile, weights_dir=path)
    dec = s.decoder
    if not dec.trace_enabled:
        raise SystemExit("decode trace is off (MEDGEMMA_DECODE_TRACE / ttsim); nothing to compare")
    steps = []
    try:
        for i, stem in enumerate(ORDER):
            batch = batch_of(stem)
            start = int(batch["input_ids"].shape[1])

            dec.trace_enabled = False
            first = s.next_token_logits(batch)
            toks, eager = [int(first.argmax())], []
            for k in range(a.steps):
                eager.append(s.decode_logits(toks[-1], start + k))
                toks.append(int(eager[-1].argmax()))

            dec.trace_enabled = True
            first_t = s.next_token_logits(batch)
            traced, replayed = [], []
            for k in range(a.steps):
                live = dec._trace
                traced.append(s.decode_logits(toks[k], start + k))
                replayed.append(live is not None and dec._trace is live)
            if not dec.trace_enabled:
                raise RuntimeError("trace capture failed; see the RuntimeWarning")

            rows = []
            for k, (e, t) in enumerate(zip(eager, traced)):
                rows.append({"event": "step", "request": i, "sample": stem, "step": k + 1, "pos": start + k,
                             "token_in": toks[k], "replayed": replayed[k], "max_abs_diff": float((e - t).abs().max()),
                             "bitwise_equal": bits_equal(e, t), "pcc": pcc(e, t), "top1_untraced": int(e.argmax()),
                             "top1_traced": int(t.argmax())})
                emit(rows[-1])
            steps += rows
            emit({"event": "request", "request": i, "sample": stem, "prompt_tokens": start, "steps": a.steps,
                  "prefill_logits_equal": bits_equal(first, first_t), "tokens": toks,
                  "trace": "replayed live trace" if all(replayed) else "captured",
                  "all_bitwise_equal": all(r["bitwise_equal"] for r in rows)})

        dec.trace_enabled = True
        batch = batch_of("text_question")
        start, tok = int(batch["input_ids"].shape[1]), int(s.next_token_logits(batch).argmax())
        s.decode_logits(tok, start)
        tr = dec._trace
        whole, replay, readback = [], [], []
        for k in range(1, a.timing_steps + 1):
            t0 = time.perf_counter()
            tok = int(s.decode_logits(tok, start + k).argmax())
            whole.append((time.perf_counter() - t0) * 1e3)
        for _ in range(a.timing_steps):
            t0 = time.perf_counter()
            ttnn.execute_trace(s.mesh, tr.id, cq_id=0, blocking=False)
            ttnn.synchronize_device(s.mesh)
            replay.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            ttnn.to_torch(tr.logits)
            readback.append((time.perf_counter() - t0) * 1e3)
        med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
        emit({"event": "timing", "n": a.timing_steps, "step_ms_p50": med(whole), "replay_to_done_ms_p50": med(replay),
              "logits_readback_ms_p50": med(readback), "step_ms_min": min(whole), "step_ms_max": max(whole),
              "logits_shape": list(tr.logits.shape), "logits_dtype": str(tr.logits.dtype)})
    finally:
        s.close()
    done = summary(steps)
    emit({"event": "done", **done})
    return 0 if done["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
