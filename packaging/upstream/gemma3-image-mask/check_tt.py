"""tt-side check for patch 0001 on Blackhole (ttsim or a p150): decoder layer 0 of MedGemma-4B, real weights.

One layer, teacher-forced from HF's fp32 `inputs_embeds` for a VQA-RAD prompt (295 tokens, 256 image tokens), run
three ways through upstream `TransformerBlock` with the patch applied:
  patched              the patch's masks (image tokens bidirectional within their image)
  unpatched            no mask, so SDPA runs `is_causal=True` exactly as unpatched tt-metal does
  negctl_no_causality  an all-zero additive mask: a plausible wrong mask (causality dropped) that the gate must reject
Each output is scored on image and text rows against HF with the image mask and HF without it (hf_layer_ref.py).
Run inside the ttsim VM through packaging/sim_run.sh. Gate: gate.py.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(HERE))

from tt_medgemma.tt.overlay import install  # noqa: E402

install()

import torch  # noqa: E402

from gate import verdict  # noqa: E402
from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.tt.profiles import PROFILES  # noqa: E402
from tt_medgemma.tt.runtime import DATA, check_tt_metal_pin, make_args, open_mesh  # noqa: E402

SAMPLE = "vqa_rad_test_0000"
# hf_layer_ref.py outputs the p150 runs of 2026-12-11 were scored against (refs_restore.json). No checksum of them was
# recorded before that day; the image one equals the manifest-checked golden decoder.layer00 exactly.
REF_SHA256 = {"image": "f9b9c9df7aa21b0503d4094d8a20949d547b627aedf98a09d8db94d93b709bcf",
              "causal": "2a620adc93d9804d427b24dbca3c00e6fcfa716fa96ea3bb0b78b769c4ac727b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="fast")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from models.demos.multimodal.gemma3.tt.prefill_mask import prefill_masks, prefill_masks_to_device

    from tt_medgemma.tt.decoder import TextDecoder, padded_len

    sha = check_tt_metal_pin()
    profile = PROFILES[a.profile]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("")
    tag = {"profile": profile.name, "sample": SAMPLE, "layer": 0, "tt_metal": sha[:8]}

    def emit(rec):
        rec = rec | tag
        with a.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    is_image = compare.golden(SAMPLE, "input.token_type_ids")[0] == 1
    x_host = compare.golden(SAMPLE, "decoder.inputs_embeds")
    for n, want in REF_SHA256.items():
        have = hashlib.sha256((DATA / "upstream" / f"hf_layer00_{n}.pt").read_bytes()).hexdigest()
        if have != want:
            sys.exit(f"hf_layer00_{n}.pt sha256 {have} is not the recorded {want}")
    refs = {n: torch.load(DATA / "upstream" / f"hf_layer00_{n}.pt", weights_only=True) for n in REF_SHA256}
    s = x_host.shape[1]
    p = padded_len(s)
    outs = {}
    with open_mesh() as mesh:
        t = time.perf_counter()
        args = make_args(mesh, profile, max_seq_len=max(1024, p))
        dec = TextDecoder(mesh, args, args.load_state_dict(), profile)
        block, rot = dec.layer(0), dec.rot_mats(p)
        masks = prefill_masks(torch.cat([is_image, torch.zeros(p - s, dtype=torch.bool)]), args.sliding_window)
        zero = torch.zeros_like(masks[0])
        variants = {"patched": prefill_masks_to_device(masks, mesh), "unpatched": None,
                    "negctl_no_causality": prefill_masks_to_device((zero, zero), mesh)}
        emit({"event": "built", "sim_wall_s": time.perf_counter() - t, "seq_len": s, "padded": p,
              "image_tokens": int(is_image.sum())})
        for name, m in variants.items():
            t = time.perf_counter()
            outs[name] = dec.to_host(dec.run_layer(block, dec.to_device(x_host), rot, m), s)
            emit({"event": "ran", "variant": name, "sim_wall_s": time.perf_counter() - t})
    save = DATA / "upstream" / f"tt_layer00_{profile.name}.pt"
    torch.save(outs, save)

    pcc = {}
    for name, y in outs.items():
        for rows, sel in (("image", is_image), ("text", ~is_image)):
            for ref, r in (("hf_image", refs["image"]), ("hf_causal", refs["causal"])):
                m = compare.metric("decoder.layer00", y[:, sel], r[:, sel], rows=rows)
                pcc[(name, rows, ref)] = m.pcc
                emit(m.row() | {"variant": name, "ref": ref})
    sel = is_image
    hf_delta = (refs["image"] - refs["causal"])[:, sel]
    tt_delta = (outs["patched"] - outs["unpatched"])[:, sel]
    emit(compare.metric("image-row mask effect (patched - unpatched vs HF image - HF causal)", tt_delta, hf_delta,
                        rows="image").row() | {"event": "mask_effect"})
    for as_patched in ("patched", "negctl_no_causality"):
        emit({"event": "verdict"} | verdict(pcc, as_patched=as_patched))
    v = verdict(pcc)
    assert v["pass"], v
    assert not verdict(pcc, as_patched="negctl_no_causality")["pass"], "negative control passed the gate"


if __name__ == "__main__":
    main()
