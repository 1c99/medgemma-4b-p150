"""KV decode on the device agrees with prefill: decoding token t at position S gives the logits a prefill of the
S+1-token prompt gives at its last position.

One short text prompt, a chain prefix of --layers (so it fits the simulator), resident layers. One prefill, then
--steps decode forwards (step k feeds the previous argmax at position S+k-1, so later steps read K/V that earlier
decode steps wrote). Afterwards each grown prompt is prefilled from scratch and compared at its last position.
The negative control repeats step 1 with the token written one position late (cache slot and RoPE at S+1), which
must disagree. Writes one JSON line to --out.

--sample long_text uses the 1497-token golden prompt instead: decode positions pass the 1024-token sliding window, so
layer 0 (sliding) must drop the oldest key in decode exactly as the prefill does (the prefill's window was checked
against HF fp32 teacher-forced, the long-prompt runs of run_decoder_stages.py).

    python code/scripts/check_decode.py --profile fast --layers 0:2 --steps 2 --out eval/sim/runs/decode_smoke_fast.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.tt.profiles import PROFILES  # noqa: E402
from tt_medgemma.tt.runtime import check_tt_metal_pin, make_args, open_mesh  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="fast")
    ap.add_argument("--layers", default="0:2")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--sample", help="golden sample whose input_ids are the prompt (default: a 13-token text prompt)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sha = check_tt_metal_pin()
    import torch

    from tt_medgemma.host.preprocess import encode
    from tt_medgemma.reference.model import load_processor
    from tt_medgemma.tt.decoder import TextDecoder, padded_len
    from tt_medgemma.weights import MEDGEMMA_4B_IT

    lo, hi = (int(x) for x in a.layers.split(":"))
    layers = range(lo, hi)
    processor = load_processor(MEDGEMMA_4B_IT)
    ids = (compare.golden(a.sample, "input.input_ids") if a.sample else
           encode(processor, [{"role": "user", "content": [{"type": "text", "text": "Warm-up."}]}])["input_ids"])
    s = int(ids.shape[1])
    profile = PROFILES[a.profile]
    steps, wall = [], {}

    def timed(name, fn):
        t = time.perf_counter()
        out = fn()
        wall.setdefault(name, []).append(round(time.perf_counter() - t, 1))
        return out

    def agree(got, ref):
        return {"pcc": compare.pcc(got, ref), "max_abs": float((got - ref).abs().max()),
                "top1_decode": int(got.argmax()), "top1_prefill": int(ref.argmax()),
                "top1_agree": int(got.argmax()) == int(ref.argmax()), "finite": bool(torch.isfinite(got).all())}

    with open_mesh() as mesh:
        args = make_args(mesh, profile, max_seq_len=max(1024, padded_len(s + a.steps + 1)))
        dec = TextDecoder(mesh, args, args.load_state_dict(), profile, resident=True)
        logits = timed("prefill", lambda: dec.prefill(dec.embed(ids), layers=layers))
        first, toks, decoded = int(logits.argmax()), [], []
        for k in range(1, a.steps + 1):
            toks.append(int(logits.argmax()))
            logits = timed("decode", lambda: dec.decode(toks[-1], s + k - 1, layers=layers))
            decoded.append(logits)
        for k in range(1, a.steps + 1):
            grown = torch.cat([ids, torch.tensor([toks[:k]])], dim=1)
            ref = timed("prefill", lambda: dec.prefill(dec.embed(grown), layers=layers))
            if k == 1:
                ref1 = ref
            steps.append({"step": k, "pos": s + k - 1, "token": toks[k - 1]} | agree(decoded[k - 1], ref))
        timed("prefill", lambda: dec.prefill(dec.embed(ids), layers=layers))
        late = timed("decode", lambda: dec.decode(first, s + 1, layers=layers))
        negctl = {"negative_control": "step 1 written at position S+1"} | agree(late, ref1)
    rec = {"check": "kv_decode_vs_prefill", "profile": profile.name, "layers": a.layers, "seq_len": s,
           "sample": a.sample or "warm-up text", "sliding_window": args.sliding_window,
           "tt_metal": sha[:8], "steps": steps, "negative_control": negctl, "sim_wall_s": wall}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    ok = all(x["finite"] and x["top1_agree"] for x in steps)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
