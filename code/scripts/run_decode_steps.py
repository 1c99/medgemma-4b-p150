"""KV-cache decode accuracy on the device against the fp32 decode goldens (run inside the ttsim VM).

One 34-layer prefill from the golden `decoder.inputs_embeds` (image-block mask for an image prompt, as TTSession
serves it) fills every layer's KV cache. Then --steps decode forwards at seq len 1, teacher-forced: step k feeds the
fp32 greedy token `decode.greedy_tokens[k-1]` at position S+k-1, so every step is scored against the golden
`decode.stepNN.logits` computed from the same history. Each step writes a stage row (PCC, NRMSE) and a `logits` event
(top-1 and top-5 against fp32). When top-1 agrees at every step, the device's own greedy run produces the same tokens.
--ref <file.pt> scores a sample without decode goldens (long_text, past the 1024-token sliding window) against an fp32
CPU reference written by cpu_fp32_decode_ref.py from the same golden decoder.inputs_embeds.
--features <file.pt> puts a device vision tower's mm_projector output (run_vision_stages.py --save-features) in the
image rows of the golden prompt, so the device decoder sees what the server's backend gives it; still scored against
fp32 on the golden features.

--negctl pos+1  negative control: every decode token is written one position late (cache slot and RoPE), so the
                cache holds a hole at S and positions are shifted. It must fail the frozen decode gates.

    python code/scripts/run_decode_steps.py --profile fast --sample medqa_test_0000_text --out eval/sim/runs/decode_fast_text.jsonl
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
from tt_medgemma.weights import active  # noqa: E402
from tt_medgemma.tt.runtime import check_tt_metal_pin, make_args, open_mesh  # noqa: E402

NEGCTL = {"pos+1": 1}


def run_tag(a, profile: str, sha: str, max_seq_len: int) -> dict:
    """Fields every record of the run carries. max_seq_len sizes the KV cache: max(1024, padded prompt) here, 4096 in
    the server."""
    tag = {"profile": profile, "sample": a.sample, "mode": "decode", "mask": "image", "tt_metal": sha[:8],
           "max_seq_len": max_seq_len, "input": "golden decoder.inputs_embeds"}
    if a.features:
        tag["input"] = f"device features {a.features.name} in the image rows of golden decoder.inputs_embeds"
    if a.ref:
        tag["reference"] = f"fp32 CPU {a.ref.name}"
    if a.negctl:
        tag["negative_control"] = f"decode token written at position S+k-1+{NEGCTL[a.negctl]} (cache slot and RoPE)"
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--sample", default="medqa_test_0000_text")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--negctl", choices=sorted(NEGCTL))
    ap.add_argument("--ref", type=Path, help="fp32 CPU reference .pt (cpu_fp32_decode_ref.py) for a sample without "
                                             "decode goldens")
    ap.add_argument("--features", type=Path, help="device mm_projector .pt for the image rows")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    sha = check_tt_metal_pin()
    from tt_medgemma.tt.overlay import install

    install()
    import torch

    from tt_medgemma.tt.decoder import TextDecoder, padded_len

    profile = PROFILES[a.profile]
    get = compare.reference(a.sample, a.ref)
    ids = get("input.input_ids")
    stages = compare.stages(a.sample)
    is_image = (get("input.token_type_ids")[0] == 1 if "input.token_type_ids" in stages
                else torch.zeros(ids.shape[1], dtype=torch.bool))
    greedy = get("decode.greedy_tokens").tolist()
    s = ids.shape[1]
    assert a.steps <= len(greedy) - 1, f"{a.sample} has {len(greedy) - 1} golden decode steps"
    shift = NEGCTL.get(a.negctl, 0)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    log = a.out.open("a")
    max_seq_len = max(1024, padded_len(s))
    tag = run_tag(a, profile.name, sha, max_seq_len)

    def emit(rec):
        rec |= tag
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    def score(stage, got, golden_stage, t0, **extra):
        ref = get(golden_stage)
        emit(compare.metric(stage, got, ref).row() | {"sim_wall_s": time.perf_counter() - t0})
        ev = compare.logits_event(ref, got)
        emit({"event": "logits", "for_stage": stage} | ev | extra)
        return ev["top1_tt"]

    with open_mesh() as mesh:
        t = time.perf_counter()
        args = make_args(mesh, profile, max_seq_len=max_seq_len)
        dec = TextDecoder(mesh, args, args.load_state_dict(), profile, resident=True)
        masks = None
        if is_image.any():
            from models.demos.multimodal.gemma3.tt.prefill_mask import prefill_masks, prefill_masks_to_device

            pad = torch.zeros(padded_len(s) - s, dtype=torch.bool)
            masks = prefill_masks_to_device(prefill_masks(torch.cat([is_image, pad]), args.sliding_window), mesh)
        emit({"event": "built", "model": active().key, "sim_wall_s": time.perf_counter() - t, "seq_len": s, "padded": padded_len(s),
              "steps": a.steps, "greedy_ref": greedy[: a.steps + 1]})

        t0 = time.perf_counter()
        embeds = get("decoder.inputs_embeds")
        if a.features:
            embeds = compare.with_image_features(embeds, get("input.token_type_ids"),
                                                 torch.load(a.features, weights_only=True).float())
        logits = dec.prefill(embeds, attn_masks=masks)
        own = [score("prefill.logits_last", logits, "prefill.logits_last", t0, step=0, pos=s - 1)]
        for k in range(1, a.steps + 1):
            t0 = time.perf_counter()
            pos = s + k - 1 + shift
            logits = dec.decode(greedy[k - 1], pos)
            own.append(score(f"decode.step{k:02d}.logits", logits, f"decode.step{k:02d}.logits", t0,
                             step=k, pos=pos, token_in=greedy[k - 1]))
    emit({"event": "greedy", "greedy_tt": own, "greedy_ref": greedy[: a.steps + 1],
          "all_top1_agree": own == greedy[: a.steps + 1]})
    emit({"event": "done"})


if __name__ == "__main__":
    main()
