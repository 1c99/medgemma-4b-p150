#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The card's speed table, batch 1: each --part measures some rows and appends them as JSON lines to --out.

    python code/scripts/speed_table.py --part device --profile fast --out speed.jsonl    # tower, prefill, decode step
    python code/scripts/speed_table.py --part python --profile fast --out speed.jsonl    # TTFT and model(...) call
    python code/scripts/speed_table.py --part served --url http://127.0.0.1:20000 --out speed.jsonl
    python code/scripts/speed_table.py --render speed.jsonl --profile fast               # markdown table

Decode replays a captured ttnn trace (TextDecoder, MEDGEMMA_DECODE_TRACE); vision and prefill run untraced. A record's
`traced` says whether its decode steps were traced. Device rows open a TTSession, run each stage once to compile,
then time --iters calls, each ending in the host readback of its output. The decode rows alternate untraced and
traced runs of --decode-steps tokens from the same prefill (A, B, A, B, after one warm-up run of each), and refuse a
traced run whose tokens differ from the untraced run's. Rows that take an image alternate the
sample and its mirror image, so the session's same-pixels vision-feature cache never skips the tower. Records made
on ttsim render as "not a speed"; rows with no record render as NOT_RUN.
"""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))
SAMPLES = REPO / "code" / "tt_medgemma" / "samples"
WHERE = ("p150", "ttsim")
NOT_RUN = "runs on p150; not yet run"
TTFT_SAMPLE, CALL_SAMPLE, TEXT_SAMPLE = "vqa_rad_test_0000", "cxr_describe", "text_question"


@dataclass(frozen=True)
class Row:
    label: str
    part: str
    per_token: bool = False


ROWS = {
    "vision_device": Row("Vision tower + projector, device (one 896 x 896 image, 256 image tokens)", "device"),
    "prefill_image_device": Row("Prefill, image prompt (VQA-RAD sample, 295 tokens; image features already computed)",
                                "device"),
    "prefill_text_device": Row("Prefill, text prompt (text sample)", "device"),
    "decode_step_device": Row("Decode, one token at batch 1 (KV cache)", "device", per_token=True),
    "decode_step_untraced_device": Row("Decode, one token at batch 1, untraced fallback (MEDGEMMA_DECODE_TRACE=0)",
                                       "device", per_token=True),
    "ttft_python": Row("Time to first token, Python `model(image, prompt, max_new_tokens=1)`, VQA-RAD sample "
                       "(preprocess, tower, prefill, detokenize)", "python"),
    "python_call": Row("Python `model(...)`, chest X-ray sample, 8 new tokens", "python"),
    "served_predict": Row("Served `POST /predict`, chest X-ray sample, 8 new tokens (client wall time)", "served"),
}


def stats(values) -> dict:
    xs = sorted(float(v) for v in values)
    if not xs:
        raise ValueError("no samples")
    mid = len(xs) // 2
    p50 = xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2
    return {"p50": round(p50, 3), "min": round(xs[0], 3), "max": round(xs[-1], 3), "n": len(xs)}


def _git(*args) -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


CODE_HEAD = _git("rev-parse", "HEAD")
CODE_DIRTY = bool(_git("status", "--porcelain", "--untracked-files=no", "code"))


def where_now() -> str:
    return "ttsim" if os.environ.get("TT_METAL_SIMULATOR") else "p150"


def make_record(row: str, *, where: str, profile: str, values_ms, traced: bool = False, **extra) -> dict:
    if row not in ROWS:
        raise ValueError(f"row {row!r} is not one of {sorted(ROWS)}")
    if where not in WHERE:
        raise ValueError(f"where {where!r} is not one of {WHERE}")
    from tt_medgemma.weights import active

    return {"row": row, "where": where, "profile": profile, "model": active().key, "traced": bool(traced),
            "ms": stats(values_ms),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_head": CODE_HEAD, "code_dirty": CODE_DIRTY,
            "host_loadavg": [round(x, 2) for x in os.getloadavg()], **extra}


def cell(rec: dict | None) -> str:
    if rec is None:
        return NOT_RUN
    m = rec["ms"]
    if rec["where"] == "ttsim":
        return f"not a speed: {m['p50'] / 1e3:.1f} s ttsim wall clock, n={m['n']}. {NOT_RUN}"
    rate = f", {1e3 / m['p50']:.1f} tok/s" if ROWS[rec["row"]].per_token else ""
    how = "decode traced" if rec.get("traced") else "untraced"
    return f"{m['p50']:.1f} ms{rate} (min {m['min']:.1f} / max {m['max']:.1f}, n={m['n']}, {how}, p150)"


def render(records: list[dict], profile: str) -> str:
    latest = {r["row"]: r for r in records if r["profile"] == profile}
    lines = [f"| {profile} profile, batch 1 | value |", "|---|---|"]
    lines += [f"| {row.label} | {cell(latest.get(key))} |" for key, row in ROWS.items()]
    return "\n".join(lines) + "\n"


def image_pair(path: Path) -> tuple[bytes, bytes]:
    """The image and its left-right mirror, as PNG bytes of the same size and different pixels."""
    from PIL import Image, ImageOps

    img = Image.open(path)
    img.load()
    out = []
    for im in (img, ImageOps.mirror(img)):
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        out.append(buf.getvalue())
    return out[0], out[1]


def request(stem: str) -> dict:
    return json.loads((SAMPLES / f"{stem}.request.json").read_text())


def server_info(url: str, profile: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/info", timeout=60) as r:
        info = json.loads(r.read())
    if info.get("backend") != "tt":
        raise RuntimeError(f"the server runs backend {info.get('backend')!r}, not tt")
    if info.get("profile") != profile:
        raise RuntimeError(f"the server runs profile {info.get('profile')!r}, not {profile!r}")
    return info


def served_part(url: str, *, profile: str, iters: int, max_new_tokens: int = 8, timeout: float = 3600.0) -> dict:
    """One warm-up request, then ``iters`` timed /predict requests of the chest X-ray sample, alternating images."""
    info = server_info(url, profile)
    where = "ttsim" if (info.get("device") or {}).get("simulator") else "p150"
    spec = request(CALL_SAMPLE)
    images = [base64.b64encode(b).decode("ascii") for b in image_pair(SAMPLES / spec["image_file"])]
    wall, server, tokens = [], {}, []
    for i in range(iters + 1):
        body = json.dumps({"prompt": spec["prompt"], "system": spec["system"], "image": {"data": images[i % 2]},
                           "max_new_tokens": max_new_tokens}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/predict", data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"POST /predict: HTTP {e.code}") from e
        dt = (time.perf_counter() - t0) * 1e3
        if i == 0:
            continue
        wall.append(dt)
        tokens.append(len(out.get("token_ids") or []))
        for k, v in (out.get("timing_ms") or {}).items():
            server.setdefault(k, []).append(v)
    device = server_info(url, profile).get("device") or {}  # after the requests: a failed capture turns it off
    return make_record("served_predict", where=where, profile=profile, values_ms=wall,
                       traced=bool(device.get("decode_trace")), url=url, new_tokens=tokens, server_device=device, server_timing_ms={k: stats(v) for k, v in server.items()})


def python_part(*, profile: str, iters: int, where: str, max_new_tokens: int = 8) -> list[dict]:
    """Warm `model(...)` calls. With the decode trace on, calls alternate traced and untraced decode, so a busy shared
    host slows both sides alike; the untraced side goes in the record as `untraced_ms`. Each image must give the same
    tokens on every call, traced or not."""
    from tt_medgemma import MedGemma

    records = []
    with MedGemma.from_pretrained(backend="tt", profile=profile, warmup=True) as model:
        decoder = getattr(getattr(model._runner, "__self__", None), "decoder", None)  # the TTSession's TextDecoder
        sides = (True, False) if decoder is not None and decoder.trace_enabled else (False,)
        for row, stem, n in (("ttft_python", TTFT_SAMPLE, 1), ("python_call", CALL_SAMPLE, max_new_tokens)):
            spec = request(stem)
            pair = image_pair(SAMPLES / spec["image_file"])
            wall, gen, tokens = {t: [] for t in sides}, {t: [] for t in sides}, {}
            # images switch every call, so the session's vision-feature cache never skips the tower; sides switch
            # every two calls, so each side sees both images; the first two calls of each side warm up
            for i in range(2 * len(sides) * (-(-iters // 2) + 1)):
                traced, image = sides[(i // 2) % len(sides)], i % 2
                if decoder is not None:
                    decoder.trace_enabled = traced
                t0 = time.perf_counter()
                out = model(spec["prompt"], image=pair[image], system=spec["system"], max_new_tokens=n)
                dt = (time.perf_counter() - t0) * 1e3
                if traced and not decoder.trace_enabled:
                    raise RuntimeError(f"{row}: the decode trace turned off during a traced call (capture failed)")
                tokens.setdefault((traced, image), set()).add(tuple(out.token_ids))
                if i < 2 * len(sides):
                    continue
                wall[traced].append(dt)
                gen[traced].append(out.timing_ms["generate"])
            if decoder is not None:
                decoder.trace_enabled = sides[0]
            for image in (0, 1):
                seen = set().union(*(tokens[(t, image)] for t in sides))
                if len(seen) != 1:
                    raise RuntimeError(f"{row}: image {image} gave different tokens across calls: {sorted(seen)}")
            extra = {"untraced_ms": stats(wall[False]), "untraced_generate_ms": stats(gen[False])} if len(sides) == 2 else {}
            records.append(make_record(row, where=where, profile=profile, values_ms=wall[sides[0]], traced=sides[0],
                                       new_tokens=sorted({len(t) for ts in tokens.values() for t in ts}),
                                       prompt_tokens=out.prompt_tokens,
                                       generate_ms=stats(gen[sides[0]]), device=model.device_info, **extra))
    return records


def timed(fn, iters: int) -> list[float]:
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def device_part(*, profile: str, iters: int, where: str, decode_steps: int, decode_reps: int) -> list[dict]:
    """Tower, image prefill, text prefill and decode steps of one TTSession; each sample ends in a host readback."""
    import ttnn
    from transformers import AutoProcessor

    from tt_medgemma.api import MedGemma, build_messages
    from tt_medgemma.host.preprocess import encode
    from tt_medgemma.tt.backend import TTSession

    path, _ = MedGemma.resolve_weights()
    processor = AutoProcessor.from_pretrained(path)

    def batch_of(stem):
        spec = request(stem)
        image = SAMPLES / spec["image_file"] if spec.get("image_file") else None
        return dict(encode(processor, build_messages(spec["prompt"], image, spec.get("system"))))

    img, txt = batch_of(TTFT_SAMPLE), batch_of(TEXT_SAMPLE)
    s = TTSession(profile, weights_dir=path)
    base = {"where": where, "profile": profile, "dispatch": s.dispatch, "grid": list(s.grid)}
    try:
        pixels = img["pixel_values"].float()
        tower = lambda: ttnn.to_torch(s.vision.forward(pixels))  # noqa: E731
        tower()
        vision = timed(tower, iters)
        s.next_token_logits(img)  # computes and caches this image's features
        pre_img = timed(lambda: s.next_token_logits(img), iters)
        s.next_token_logits(txt)
        pre_txt = timed(lambda: s.next_token_logits(txt), iters)

        def decode_run(traced: bool):
            s.decoder.trace_enabled = traced
            pos, tok, steps, toks = int(txt["input_ids"].shape[1]), int(s.next_token_logits(txt).argmax()), [], []
            for _ in range(decode_steps):
                t0 = time.perf_counter()
                tok = int(s.decode_logits(tok, pos).argmax())
                steps.append((time.perf_counter() - t0) * 1e3)
                toks.append(tok)
                pos += 1
            return steps, toks

        decode_run(False)  # compiles the decode programs
        decode_run(True)  # captures the trace
        eager, traced = [], []
        for _ in range(decode_reps):
            a, ta = decode_run(False)
            b, tb = decode_run(True)
            if ta != tb:
                raise RuntimeError(f"traced decode tokens {tb} differ from untraced {ta}")
            eager += a
            traced += b
    finally:
        s.close()
    start = int(txt["input_ids"].shape[1])
    return [make_record("vision_device", values_ms=vision, **base),
            make_record("prefill_image_device", values_ms=pre_img, prompt_tokens=int(img["input_ids"].shape[1]), **base),
            make_record("prefill_text_device", values_ms=pre_txt, prompt_tokens=int(txt["input_ids"].shape[1]), **base),
            make_record("decode_step_device", values_ms=traced, traced=True, start_pos=start, runs=decode_reps,
                        tokens=tb, **base),
            make_record("decode_step_untraced_device", values_ms=eager, start_pos=start, runs=decode_reps, **base)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["device", "python", "served"])
    ap.add_argument("--render", metavar="JSONL", help="print the markdown table from these records")
    ap.add_argument("--profile", choices=["fast", "accurate"], default="fast")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--decode-reps", type=int, default=3, help="alternating untraced/traced decode runs per side")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--out", help="append the records here as JSON lines")
    a = ap.parse_args()
    if a.render:
        print(render([json.loads(ln) for ln in Path(a.render).read_text().splitlines() if ln.strip()], a.profile), end="")
        return 0
    if not a.part:
        ap.error("--part or --render is required")
    where = where_now()
    if a.part == "device":
        records = device_part(profile=a.profile, iters=a.iters, where=where, decode_steps=a.decode_steps,
                              decode_reps=a.decode_reps)
    elif a.part == "python":
        records = python_part(profile=a.profile, iters=a.iters, where=where, max_new_tokens=a.max_new_tokens)
    else:
        records = [served_part(a.url, profile=a.profile, iters=a.iters, max_new_tokens=a.max_new_tokens)]
    for r in records:
        r["argv"] = sys.argv
        print(json.dumps(r), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
