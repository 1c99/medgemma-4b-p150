"""Per-layer PCC of the TTNN text decoder prefill against the fp32 goldens (run inside the ttsim VM).

--mode chain    one prefill from `decoder.inputs_embeds`; each layer sees the device's own upstream output.
                --vision-from <file.pt> replaces the golden embeddings with the device path end to end:
                TT token embedding, image positions overwritten by a device vision tower output.
--mode teacher  each listed layer gets the golden output of the previous layer.
--mask image    the served masking: image tokens attend bidirectionally within their image (needs the patch
                overlay); a prompt without an image runs tt-metal's causal SDPA, as TTSession does.
--mask causal   tt-metal's unpatched causal prefill.

Each layer is also scored on image-token rows and text rows separately (`rows`).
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


def parse_layers(s: str, n: int) -> list[int]:
    if s == "none":
        return []
    a, sep, b = s.partition(":")
    return list(range(int(a or 0), int(b) if b else n)) if sep else [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--sample", default="vqa_rad_test_0000")
    ap.add_argument("--mode", choices=["chain", "teacher"], required=True)
    ap.add_argument("--mask", choices=["image", "causal"], required=True)
    ap.add_argument("--layers", default=":", help="e.g. 0:9 or 0,5; chain mode with a subset is a code-path smoke only")
    ap.add_argument("--vision-from", type=Path, help="chain mode: device vision tokens [1,256,2560] (.pt)")
    ap.add_argument("--perturb-weights", type=float, default=0.0, help="negative control: add N(0, s*std) to decoder weights")
    ap.add_argument("--with-head", action="store_true", help="teacher mode: final norm + LM head on golden decoder.layer33")
    ap.add_argument("--save-logits", type=Path)
    ap.add_argument("--ckpt", type=Path, help="chain mode: resumable checkpoint file (host copy of the latest layer output)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    sha = check_tt_metal_pin()
    if a.mask == "image":
        from tt_medgemma.tt.overlay import install

        install()
    import torch

    from tt_medgemma.tt.decoder import TextDecoder, padded_len

    profile = PROFILES[a.profile]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    log = a.out.open("a")
    tag = {"profile": profile.name, "sample": a.sample, "mode": a.mode, "mask": a.mask, "tt_metal": sha[:8],
           "input": "device vision + device embedding" if a.vision_from else "golden decoder.inputs_embeds"}
    if a.perturb_weights:
        tag["negative_control"] = f"decoder weights + N(0, {a.perturb_weights}*std)"

    def emit(rec):
        rec |= tag
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    ids = compare.golden(a.sample, "input.input_ids")
    is_image = compare.golden(a.sample, "input.token_type_ids")[0] == 1
    s = ids.shape[1]

    def score(stage, got, t0):
        g = compare.golden(a.sample, stage)
        extra = {}
        if stage.startswith("decoder.layer"):
            # Gemma3's residual stream puts ~90% of its energy in one channel (443 at layer 33 on this sample), which
            # the final RMSNorm weight zeroes; a flattened PCC is dominated by it, so also score the other channels
            e = (g.double() ** 2).flatten(0, -2).sum(0)
            out = (e / e.sum() > 0.05).nonzero().flatten()
            keep = torch.ones(g.shape[-1], dtype=torch.bool)
            keep[out] = False
            m = compare.metric(stage, got[..., keep], g[..., keep])
            extra = {"outlier_channels": out.tolist(), "pcc_excl_outlier": m.pcc, "nrmse_excl_outlier": m.nrmse}
        emit(compare.metric(stage, got, g).row() | {"sim_wall_s": time.perf_counter() - t0} | extra)
        if stage.startswith("decoder.") and is_image.any():
            for rows, sel in (("image", is_image), ("text", ~is_image)):
                emit(compare.metric(stage, got[:, sel], g[:, sel], rows=rows).row())

    with open_mesh() as mesh:
        t = time.perf_counter()
        args = make_args(mesh, profile, max_seq_len=max(1024, padded_len(s)), cache_tag=f"perturbed{a.perturb_weights}" if a.perturb_weights else "")
        state_dict = args.load_state_dict()
        if a.perturb_weights:
            g = torch.Generator().manual_seed(0)
            for k, v in state_dict.items():
                if k.startswith("layers.") and v.is_floating_point() and v.dim() == 2:
                    state_dict[k] = v + torch.randn(v.shape, generator=g).to(v.dtype) * (a.perturb_weights * v.float().std())
        dec = TextDecoder(mesh, args, state_dict, profile)
        masks = None
        if a.mask == "image" and is_image.any():
            from models.demos.multimodal.gemma3.tt.prefill_mask import prefill_masks, prefill_masks_to_device

            pad = torch.zeros(padded_len(s) - s, dtype=torch.bool)
            masks = prefill_masks_to_device(prefill_masks(torch.cat([is_image, pad]), args.sliding_window), mesh)
        emit({"event": "built", "model": active().key, "sim_wall_s": time.perf_counter() - t, "seq_len": s, "padded": padded_len(s)})

        if a.mode == "chain":
            if a.vision_from:
                t0 = time.perf_counter()
                emb = dec.embed(ids)
                emb[0, is_image] = torch.load(a.vision_from, weights_only=True).float().reshape(-1, emb.shape[-1])
                score("decoder.inputs_embeds", emb, t0)
            else:
                emb = compare.golden(a.sample, "decoder.inputs_embeds")
            ckpt = compare.ChainCheckpoint(a.ckpt if a.layers == ":" else None)
            saved, start = ckpt.load(), 0
            if saved is not None:
                emb, start = saved["x"], saved["next_layer"]
                emit({"event": "resumed", "after_stage": saved["stage"]})
            t0 = [time.perf_counter()]

            def on_stage(stage, host):
                score(stage, host, t0[0])
                if stage.startswith("decoder.layer"):
                    ckpt.save(stage, int(stage[-2:]) + 1, host)
                t0[0] = time.perf_counter()

            layers = None if a.layers == ":" else parse_layers(a.layers, dec.n_layers)
            logits = dec.prefill(emb, attn_masks=masks, layers=layers, on_stage=on_stage, start=start)
            ckpt.clear()
            ref = compare.golden(a.sample, "prefill.logits_last")
            top_ref, top_tt = ref.topk(5).indices.tolist(), logits.topk(5).indices.tolist()
            emit({"event": "logits", "top1_ref": top_ref[0], "top1_tt": top_tt[0], "top1_agree": top_ref[0] == top_tt[0],
                  "top5_overlap": len(set(top_ref) & set(top_tt)), "top5_ref": top_ref, "top5_tt": top_tt})
            if a.save_logits:
                a.save_logits.parent.mkdir(parents=True, exist_ok=True)
                torch.save(logits, a.save_logits)
        else:
            rot = dec.rot_mats(padded_len(s))
            for i in parse_layers(a.layers, dec.n_layers):
                src = "decoder.inputs_embeds" if i == 0 else f"decoder.layer{i - 1:02d}"
                x = dec.to_device(compare.golden(a.sample, src))
                t0 = time.perf_counter()
                out = dec.run_layer(dec.layer(i), x, rot, masks)
                score(f"decoder.layer{i:02d}", dec.to_host(out, s), t0)
            if a.with_head:
                t0 = time.perf_counter()
                normed = dec.final_norm(dec.to_device(compare.golden(a.sample, f"decoder.layer{dec.n_layers - 1:02d}")))
                score("decoder.final_norm", dec.to_host(normed, s), t0)
                t0 = time.perf_counter()
                score("prefill.logits_last", dec.lm_head_last(normed, s - 1), t0)
    emit({"event": "done"})


if __name__ == "__main__":
    main()
