"""Root cause of the device's drift from fp32 (clean-room v2 FAIL, 2026-12-17): the p150 side.

Reads what rootcause_cpu.py wrote for each sample (fp32 and bf16 CPU, teacher-forced on the fp32 token sequence) and
runs the same on the card with the accurate profile, or with one candidate change (`--knob`):

  chain   the served path: device vision tower, device embedding, image-block mask, prefill layer by layer (every
          layer's output read back), then every later fp32 token fed through KV decode (eager, every layer's output
          at the decoded position read back); logits of every step against fp32
  local   every decoder layer fed the fp32 output of the layer before it (layer 0 the fp32 merged embeddings): the
          layer's own error, beside bf16 CPU's own error on the same input
  head    final norm + LM head on the fp32 last-layer output: the head's own error

`--bench` times the served decode path (traced, as TTSession.generate) and the prefill, for the speed cost.
A knob applies on top of the profile row of the checkout it runs in (the `meta` record names the commit).

    flock ~/.p150.lock python code/scripts/rootcause_device.py --split heldout --samples medqa:75 --knob none --out x.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import cleanroom_v2_port as port  # noqa: E402

CACHE = ROOT / "eval" / "cache" / "v2"

# ---------------------------------------------------------------- knobs (one candidate change each, accurate profile)
# act_bf16             TensorGroup.ACTIVATION = BF16
# gelu_accurate        MLP GELU as UnaryWithParam(GELU, 0.0): ttnn's accurate (erf-form) GELU
# gelu_tanh            MLP GELU as GELU_TANH: the tanh form gelu_pytorch_tanh names
# norm_hifi4           every decoder RMSNorm at HiFi4 with fp32 accumulation
# lmhead_hifi4         LM head at HiFi4 with fp32 accumulation
# sdpa_decode_hifi4@N  decode SDPA at HiFi4 with fp32 accumulation, k chunk N rows


def _kcfg(fidelity="HiFi4", fp32=True, approx=False, l1acc=True):
    import ttnn

    return ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fidelity), math_approx_mode=approx,
                                            fp32_dest_acc_en=fp32, packer_l1_acc=l1acc)


def knob_profile(knob: str, prof):
    """Profile-level knobs, applied before the session builds. `a+b` applies both."""
    for k in knob.split("+"):
        if k == "act_bf16":
            prof = dataclasses.replace(prof, decoder_tensors=prof.decoder_tensors + (("ACTIVATION", "BF16"),))
        elif k.startswith("sdpa_decode_hifi4"):
            ops = tuple((g, "HIFI4_FP32" if g == "SDPA_DECODE" else v) for g, v in prof.decoder_ops)
            chunk = int(k.split("@")[1]) if "@" in k else prof.sdpa_decode_k_chunk
            prof = dataclasses.replace(prof, decoder_ops=ops, sdpa_decode_k_chunk=chunk)
    return prof


def knob_pre_build(knob: str) -> None:
    """Class-level knobs, applied before any module is built."""
    if "norm_hifi4" in knob:
        from models.common.rmsnorm import RMSNorm

        init = RMSNorm.__init__

        def patched(self, *a, **k):
            init(self, *a, **k)
            self.compute_kernel_config_hifi2 = _kcfg("HiFi4", True)
        RMSNorm.__init__ = patched


def knob_post_build(knob: str, session) -> None:
    """Knobs on the built session, before the first decoder block is built (blocks build on first use)."""
    if "gelu_tanh" in knob:  # ttnn's tanh-form GELU, the function gelu_pytorch_tanh names
        import ttnn

        session.args.mlp_activation_type = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH)
    if "gelu_accurate" in knob:  # gelu_pytorch_tanh maps to GELU with fast_and_approximate_mode=1.0 (model_config.py)
        import ttnn

        session.args.mlp_activation_type = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0)
    if "lmhead_hifi4" in knob:
        session.decoder.shell.lm_head.compute_kernel_config = _kcfg("HiFi4", True)


# ---------------------------------------------------------------- metrics


def logit_stats(dev: torch.Tensor, ref: torch.Tensor) -> dict:
    dev, ref = dev.double(), ref.double()
    p = torch.log_softmax(ref, -1)
    q = torch.log_softmax(dev, -1)
    kl = float((p.exp() * (p - q)).sum())
    pcc = float(torch.corrcoef(torch.stack([dev, ref]))[0, 1])
    return {"pcc": pcc, "top1": int(dev.argmax()) == int(ref.argmax()), "kl": kl,
            "maxabs": float((dev - ref).abs().max()), "top1_dev": int(dev.argmax()), "top1_ref": int(ref.argmax())}


def rel(dev: torch.Tensor, ref: torch.Tensor, keep: torch.Tensor | None = None) -> float:
    dev, ref = dev.double(), ref.double()
    if keep is not None:
        dev, ref = dev[..., keep], ref[..., keep]
    return float((dev - ref).norm() / ref.norm())


def keep_channels(ref: torch.Tensor) -> torch.Tensor:
    """Channels without Gemma3's outlier channel(s) (>5% of the residual energy), which the final norm weight zeroes."""
    e = (ref.double() ** 2).reshape(-1, ref.shape[-1]).sum(0)
    keep = torch.ones(ref.shape[-1], dtype=torch.bool)
    keep[(e / e.sum() > 0.05).nonzero().flatten()] = False
    return keep


# ---------------------------------------------------------------- inputs


def sample_batch(split: str, name: str):
    from PIL import Image

    ev, s = port._eval(), port.load_split(split)
    proc = port._processor(s.spec.key)
    task, row = name.split(":")
    row = int(row)
    if task == "medqa":
        d = ev.medqa_rows().iloc[row]["data"]
        return dict(ev.medqa_letter_batch(proc, d["Question"], {k: d["Options"][k] for k in ev.MEDQA_LETTERS}))
    r = ev.vqa_rad_rows().iloc[row]
    image = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
    return dict(ev.encode(proc, ev.vqa_messages(image, r["question"]), torch.float32))


def prefill_with_stages(session, batch, on_stage):
    """TTSession.next_token_logits with every layer's output read back; also returns the device masks."""
    from tt_medgemma.tt.backend import check_output

    ids = batch["input_ids"]
    emb = session.decoder.embed(ids)
    tt = batch.get("token_type_ids")
    is_image = (tt[0] == 1) if tt is not None else torch.zeros(ids.shape[1], dtype=torch.bool)
    masks = None
    if is_image.any():
        from models.demos.multimodal.gemma3.tt.prefill_mask import prefill_masks, prefill_masks_to_device

        emb[0, is_image] = session.image_features(batch["pixel_values"].float()).reshape(-1, emb.shape[-1])
        pad = torch.zeros(session._padded_len(ids.shape[1]) - ids.shape[1], dtype=torch.bool)
        masks = prefill_masks_to_device(prefill_masks(torch.cat([is_image, pad]), session.args.sliding_window),
                                        session.mesh)
    logits = session.decoder.prefill(emb, attn_masks=masks, on_stage=on_stage)
    return check_output("decoder logits", logits, constant_ok=False), emb[0], masks


def record_decode(decoder):
    """Eager decode that also reads back every layer's output row at the decoded position."""
    ttnn = decoder.ttnn
    rec: list[torch.Tensor] = []

    def wrap(block):
        def f(x, *a, **k):
            y = block(x, *a, **k)
            rec.append(ttnn.to_torch(y).float().reshape(-1, y.shape[-1])[0])
            return y
        return f

    def decode(token, pos):
        rec.clear()
        decoder.shell.layers = [wrap(decoder.block(i)) for i in range(decoder.n_layers)]
        try:
            tokens, current_pos, rot_idxs, _ = decoder.shell.prepare_inputs_decode(torch.tensor([token]),
                                                                                   torch.tensor([pos]))
            logits, _ = decoder.shell.ttnn_decode_forward(tokens, current_pos, rot_mat_idxs=rot_idxs)
            out = decoder._logits_to_host(decoder._first_row(logits))
        finally:
            decoder.shell.layers = [decoder.block(i) for i in range(decoder.n_layers)]
        return out, torch.stack(rec)
    return decode


def wrap_ops(block, store: dict, s: int):
    """Read back the outputs of one prefill block's stages (names as rootcause_cpu.OPS); returns an undo."""
    import ttnn

    def host(t):
        return ttnn.to_torch(t).float()

    def rows(t):
        return host(t).reshape(-1, t.shape[-1])[:s]

    saved = []

    def put(obj, attr, fn):
        saved.append((obj, attr, obj.__dict__.get(attr, None), attr in obj.__dict__))
        setattr(obj, attr, fn)

    def norm(name, f, also_input=None):
        def g(x, *a, **k):
            if also_input:
                store[also_input] = rows(x)
            y = f(x, *a, **k)
            store[name] = rows(y)
            return y
        return g

    def heads(name, f):
        def g(x, *a, **k):
            y = f(x, *a, **k)
            store[name] = host(y)[0, :, :s, :].permute(1, 0, 2)  # [1, H, S, D] -> [s, H, D] as HF's [B, S, H, D]
            return y
        return g
    put(block, "attention_norm", norm("attn_norm", block.attention_norm))
    put(block.attention, "forward", norm("attn", block.attention.forward))
    put(block, "ff_norm", norm("post_attn_norm", block.ff_norm))
    put(block, "pre_ff_norm", norm("pre_ff_norm", block.pre_ff_norm, also_input="mid"))
    put(block.feed_forward, "forward", norm("mlp", block.feed_forward.forward))
    put(block, "post_ff_norm", norm("post_ff_norm", block.post_ff_norm))

    def undo():
        for obj, attr, old, had in reversed(saved):
            if had:
                setattr(obj, attr, old)
            else:
                delattr(obj, attr)
    return undo


# ---------------------------------------------------------------- per sample


def diagnose(session, split: str, name: str, emit) -> None:
    od = Path(os.environ["TT_MEDGEMMA_DATA"]) / "rootcause" / split
    tag = name.replace(":", ".")
    f32, b16 = load_file(str(od / f"{tag}.fp32.safetensors")), load_file(str(od / f"{tag}.bf16.safetensors"))
    s, t = int(f32["s"]), int(f32["t"])
    toks = f32["toks"].tolist()
    batch = sample_batch(split, name)
    assert torch.equal(batch["input_ids"][0], f32["input_ids"][:s]), "prompt ids differ from the CPU run"
    outs, louts_bf = f32["outs"].float(), b16["local_outs"].float()
    n = outs.shape[0]

    # chain: prefill
    stages = {}
    logits0, emb, masks = prefill_with_stages(session, batch, lambda k, h: stages.__setitem__(k, h[0])
                                              if k.startswith("decoder.layer") else None)
    keep = [keep_channels(outs[i, :s]) for i in range(n)]
    is_image = batch.get("token_type_ids", torch.zeros_like(batch["input_ids"]))[0] == 1
    emit({"kind": "embed", "dev": rel(emb, f32["emb"][:s]), "bf16": rel(b16["emb"][:s].float(), f32["emb"][:s]),
          "dev_image": rel(emb[is_image], f32["emb"][:s][is_image]) if is_image.any() else None,
          "bf16_image": rel(b16["emb"][:s][is_image].float(), f32["emb"][:s][is_image]) if is_image.any() else None})
    for i in range(n):
        d, r, b = stages[f"decoder.layer{i:02d}"], outs[i, :s], b16["outs"][i, :s].float()
        emit({"kind": "prefill_chain", "layer": i, "dev": rel(d, r, keep[i]), "bf16": rel(b, r, keep[i]),
              "dev_last": rel(d[-1], r[-1], keep[i]), "bf16_last": rel(b[-1], r[-1], keep[i]),
              "dev_all": rel(d, r), "bf16_all": rel(b, r)})
    steps = [logits0]
    # chain: teacher-forced decode
    dec = record_decode(session.decoder)
    for k in range(1, t):
        pos = s + k - 1
        lg, hid = dec(toks[k - 1], pos)
        steps.append(lg)
        for i in range(n):
            r, b = outs[i, pos], b16["outs"][i, pos].float()
            emit({"kind": "decode_chain", "step": k, "layer": i, "dev": rel(hid[i], r, keep[i]),
                  "bf16": rel(b, r, keep[i])})
    for k, lg in enumerate(steps):
        ref, bl = f32["logits"][k], b16["logits"][k]
        row = {"kind": "logits", "step": k, "dev": logit_stats(lg, ref), "bf16": logit_stats(bl, ref)}
        if name.startswith("medqa"):
            letters = port._eval().letter_token_ids(port._processor(port.load_split(split).spec.key))
            row |= {"letters_fp32": ref[letters].tolist(), "letters_dev": lg[letters].tolist(),
                    "letters_bf16": bl[letters].tolist()}
        emit(row)
    # local: each layer on the fp32 input
    decoder = session.decoder
    from tt_medgemma.tt.decoder import padded_len

    rot = decoder.rot_mats(padded_len(s))
    ops_f, ops_b = (od / f"{tag}.ops.fp32.safetensors"), (od / f"{tag}.ops.bf16.safetensors")
    ops_f, ops_b = (load_file(str(ops_f)), load_file(str(ops_b))) if ops_f.is_file() else ({}, {})
    for i in range(n):
        src = f32["emb"][:s] if i == 0 else outs[i - 1, :s]
        x = decoder.to_device(src.unsqueeze(0))
        block, store = decoder.block(i), {}
        undo = wrap_ops(block, store, s) if f"L{i:02d}.attn" in ops_f else None
        try:
            y = decoder.run_layer(block, x, rot, masks)
        finally:
            if undo:
                undo()
        for op, d in store.items():
            r, b = ops_f[f"L{i:02d}.{op}"], ops_b[f"L{i:02d}.{op}"]
            emit({"kind": "op_local", "layer": i, "op": op, "dev": rel(d.reshape(r.shape), r),
                  "bf16": rel(b, r)})
        d = decoder.to_host(y, s)[0]
        decoder.ttnn.deallocate(y)
        r, b = outs[i, :s], louts_bf[i, :s]
        # error relative to the layer's own contribution (out - in), the part the layer computes
        delta = (r - src).double()
        emit({"kind": "prefill_local", "layer": i, "dev": rel(d, r, keep[i]), "bf16": rel(b, r, keep[i]),
              "dev_delta": float((d.double() - r.double()).norm() / delta.norm()),
              "bf16_delta": float((b.double() - r.double()).norm() / delta.norm())})
    # head: final norm + LM head on the fp32 last-layer output
    normed = decoder.final_norm(decoder.to_device(outs[n - 1, :s].unsqueeze(0)))
    hl = decoder.lm_head_last(normed, s - 1)
    emit({"kind": "head_local", "dev": logit_stats(hl, f32["logits"][0]),
          "bf16": logit_stats(b16["local_head_logits"][0], f32["logits"][0])})


def bench(session, split: str, name: str, emit, n_decode: int = 64, reps: int = 3) -> None:
    """Prefill ms of `name` (median of reps) and traced decode ms/token (median over n_decode steps after the first,
    which compiles and captures), as TTSession.generate runs them."""
    batch = sample_batch(split, name)
    s = batch["input_ids"].shape[1]
    pre = []
    for _ in range(reps):
        t0 = time.perf_counter()
        logits = session.next_token_logits(batch)
        pre.append((time.perf_counter() - t0) * 1e3)
    tok, dts = int(logits.argmax()), []
    for k in range(n_decode + 1):
        t0 = time.perf_counter()
        logits = session.decode_logits(tok, s + k)
        dts.append((time.perf_counter() - t0) * 1e3)
        tok = int(logits.argmax())
    emit({"kind": "bench", "sample": name, "prefill_ms": statistics.median(pre), "prefill_runs_ms": pre,
          "decode_ms_per_token": statistics.median(dts[1:]), "decode_first_ms": dts[0], "n_decode": n_decode,
          "traced": session.decoder.trace_enabled})


def active_model() -> str:
    from tt_medgemma.weights import active

    return active().key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--knob", default="none")
    ap.add_argument("--bench", action="store_true", help="time prefill and traced decode instead of diagnosing")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not a.bench:
        os.environ["MEDGEMMA_DECODE_TRACE"] = "0"  # every layer's decode output is read back: eager decode
    from tt_medgemma.tt import profiles
    from tt_medgemma.tt.overlay import install

    install()
    profiles.PROFILES["accurate"] = knob_profile(a.knob, profiles.PROFILES["accurate"])
    knob_pre_build(a.knob)
    from tt_medgemma.tt.backend import TTSession

    session = TTSession("accurate")
    knob_post_build(a.knob, session)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    log = a.out.open("a")
    prof = profiles.PROFILES["accurate"]
    import subprocess

    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    meta = {"knob": a.knob, "split": a.split, "git_head": head, "dirty": dirty, "model": active_model(), "decoder_tensors": prof.decoder_tensors, "decoder_ops": prof.decoder_ops,
            "sdpa_decode_k_chunk": prof.sdpa_decode_k_chunk}
    log.write(json.dumps({"kind": "meta", **meta}) + "\n")
    try:
        for name in a.samples.split(","):
            def emit(rec, name=name):
                rec = {"sample": name, "knob": a.knob, **rec}
                log.write(json.dumps(rec) + "\n")
                log.flush()
            t0 = time.time()
            (bench if a.bench else diagnose)(session, a.split, name, emit)
            print(f"{a.knob} {name}: {time.time() - t0:.1f}s", flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    main()
