"""Root cause of the device's drift from fp32 (clean-room v2 FAIL, 2026-12-17): the CPU side.

For each sample, the fp32 CPU token sequence (the clean-room v2 fp32 reference's greedy tokens; MedQA scores the
single next-token step after "Final Answer: (") is teacher-forced through the upstream model in one forward over
prompt + tokens[:-1], in the canonical host environment of GATES_V2_PREREG section 5. Three passes per sample:

  fp32        every decoder layer's output (and layer 0's input, the merged embeddings) and the logits of every step
  bf16 chain  the same in bfloat16 (`model.to(torch.bfloat16)`, the clean-room ref_bf16 and its kernel choice)
  bf16 local  bfloat16 again, but every decoder layer is fed the fp32 output of the layer before it, and the final
              norm the fp32 output of the last layer: each layer's own bf16 error, and the LM head's alone

rootcause_device.py runs the same three on the p150 and compares. Outputs are derived tensors of the gated weights
and stay in $TT_MEDGEMMA_DATA/rootcause (never committed).

    flock ~/.ram.lock python code/scripts/rootcause_cpu.py --split heldout --samples medqa:75,vqa_rad:83
"""

from __future__ import annotations

import os

CANON = {"ATEN_CPU_CAPABILITY": "avx2", "MKL_CBWR": "AVX2,STRICT", "ONEDNN_MAX_CPU_ISA": "AVX2",
         "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
os.environ.update(CANON)

import argparse  # noqa: E402
import gc  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import cleanroom_v2_port as port  # noqa: E402

torch.set_num_threads(8)
CACHE = ROOT / "eval" / "cache" / "v2"


def out_dir(split: str) -> Path:
    d = Path(os.environ["TT_MEDGEMMA_DATA"]) / "rootcause" / split
    d.mkdir(parents=True, exist_ok=True)
    return d


def sample_batch(split: str, name: str, pixel_dtype: torch.dtype):
    """(prompt batch, fp32 reference tokens) of `task:row`, built as eval.py builds it for every backend."""
    from PIL import Image

    ev, s = port._eval(), port.load_split(split)
    proc = port._processor(s.spec.key)
    task, row = name.split(":")
    row = int(row)
    if task == "medqa":
        d = ev.medqa_rows().iloc[row]["data"]
        return dict(ev.medqa_letter_batch(proc, d["Question"], {k: d["Options"][k] for k in ev.MEDQA_LETTERS})), []
    r = ev.vqa_rad_rows().iloc[row]
    image = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
    batch = dict(ev.encode(proc, ev.vqa_messages(image, r["question"]), pixel_dtype))
    toks = load_file(str(CACHE / f"{split}.fp32.safetensors"))[f"vqa_rad.{row:05d}.tokens"].long().tolist()
    return batch, toks


def teacher_batch(batch: dict, toks: list[int]) -> tuple[dict, int, int]:
    """prompt + toks[:-1]; returns (batch, prompt length S, number of scored steps T)."""
    s = batch["input_ids"].shape[1]
    extra = torch.tensor([toks[:-1]], dtype=batch["input_ids"].dtype) if len(toks) > 1 else None
    if extra is None:
        return batch, s, 1
    b = dict(batch)
    b["input_ids"] = torch.cat([b["input_ids"], extra], 1)
    b["attention_mask"] = torch.cat([b["attention_mask"], torch.ones_like(extra)], 1)
    if "token_type_ids" in b:
        b["token_type_ids"] = torch.cat([b["token_type_ids"], torch.zeros_like(extra)], 1)
    return b, s, len(toks)


OPS = {  # HF submodule -> the name rootcause_device.py gives the matching device stage
    "input_layernorm": "attn_norm", "self_attn": "attn", "post_attention_layernorm": "post_attn_norm",
    "pre_feedforward_layernorm": "pre_ff_norm", "mlp": "mlp", "post_feedforward_layernorm": "post_ff_norm",
    "self_attn.q_norm": "q_norm", "self_attn.k_norm": "k_norm", "mlp.down_proj": "mlp_down",
}
PRE_OPS = {"pre_feedforward_layernorm": "mid", "self_attn.o_proj": "attn_ctx", "mlp.down_proj": "mlp_act"}


def op_hooks(layer, i: int, s: int, store: dict) -> list:
    """Outputs (OPS) and inputs (PRE_OPS) of layer i's submodules, prompt rows only."""
    hooks = []

    def grab(name, pre):
        def f(mod, args, out=None):
            v = args[0] if pre else (out[0] if isinstance(out, tuple) else out)
            store[f"L{i:02d}.{name}"] = v[0, :s].detach().float().clone()  # [s, ...]: q/k norm see [B, S, H, D]
        return f
    for path, name in OPS.items():
        hooks.append(layer.get_submodule(path).register_forward_hook(grab(name, False)))
    for path, name in PRE_OPS.items():
        hooks.append(layer.get_submodule(path).register_forward_pre_hook(grab(name, True)))
    return hooks


def run(model, batch: dict, s: int, t: int, feed=None, feed_emb=None, ops_layers=(), ops=None):
    """One forward; returns (layer-0 input [L,D], layer outputs [n,L,D], step logits [T,V]). `feed` (layer outputs
    of another run, [n,L,D]) replaces each layer's input with the fed output of the layer before (layer 0's with
    `feed_emb`), and the final norm's input with the fed last layer output."""
    lm = model.model.language_model
    n = len(lm.layers)
    ins, outs, hooks = {}, {}, []

    def pre(i):
        def f(mod, args, kwargs):
            hs = args[0] if args else kwargs["hidden_states"]
            if i == 0:
                ins[0] = hs[0].detach().float().clone()
            if feed is not None:
                hs = (feed_emb if i == 0 else feed[i - 1]).to(hs.dtype).unsqueeze(0)
                if args:
                    args = (hs, *args[1:])
                else:
                    kwargs = {**kwargs, "hidden_states": hs}
            return args, kwargs
        return f

    def post(i):
        def f(mod, args, kwargs, out):
            o = out[0] if isinstance(out, tuple) else out
            outs[i] = o[0].detach().to(torch.bfloat16 if o.dtype == torch.bfloat16 else torch.float32).clone()
        return f

    for i, layer in enumerate(lm.layers):
        hooks.append(layer.register_forward_pre_hook(pre(i), with_kwargs=True))
        hooks.append(layer.register_forward_hook(post(i), with_kwargs=True))
    for i in ops_layers:
        hooks += op_hooks(lm.layers[i], i, s, ops)
    if feed is not None:
        def norm_pre(mod, args):
            return (feed[n - 1].to(args[0].dtype).unsqueeze(0),)
        hooks.append(lm.norm.register_forward_pre_hook(norm_pre))
    try:
        with torch.inference_mode():
            logits = model(**batch).logits[0, s - 1:s - 1 + t].float()
    finally:
        for h in hooks:
            h.remove()
    return ins[0], torch.stack([outs[i] for i in range(n)]), logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--samples", required=True, help="comma list of task:row")
    ap.add_argument("--roles", default="fp32,bf16")
    ap.add_argument("--ops-layers", default="", help="also save these layers' submodule outputs (fp32, bf16 local)")
    a = ap.parse_args()
    from tt_medgemma.reference.model import load_reference

    assert torch.backends.cpu.get_cpu_capability() == "AVX2", torch.backends.cpu.get_cpu_capability()
    spec, names, od = port.MODEL_OF[a.split], a.samples.split(","), out_dir(a.split)
    ops_layers = [int(x) for x in a.ops_layers.split(",") if x]
    for role in a.roles.split(","):
        dtype = torch.float32 if role == "fp32" else torch.bfloat16
        gc.collect()
        model = load_reference(spec, torch.float32)
        if dtype == torch.bfloat16:
            model.to(torch.bfloat16)
        for name in names:
            batch, toks = sample_batch(a.split, name, dtype)
            tb, s, t = teacher_batch(batch, toks)
            tag = name.replace(":", ".")
            t0 = time.time()
            if role == "fp32":
                ops = {}
                emb, outs, logits = run(model, tb, s, t, ops_layers=ops_layers, ops=ops)
                if ops:
                    save_file({k: v.contiguous() for k, v in ops.items()}, str(od / f"{tag}.ops.fp32.safetensors"))
                if toks:
                    assert logits.argmax(-1).tolist() == toks, (name, logits.argmax(-1).tolist(), toks)
                save_file({"emb": emb.contiguous(), "outs": outs.contiguous(), "logits": logits.contiguous(),
                           "input_ids": tb["input_ids"][0].contiguous(), "toks": torch.tensor(toks or [-1]),
                           "s": torch.tensor([s]), "t": torch.tensor([t])}, str(od / f"{tag}.fp32.safetensors"))
            else:
                ref = load_file(str(od / f"{tag}.fp32.safetensors"))
                with port.bf16_col_major_rhs():
                    emb, outs, logits = run(model, tb, s, t)
                    ops = {}
                    _, louts, llogits = run(model, tb, s, t, feed=ref["outs"], feed_emb=ref["emb"], ops_layers=ops_layers,
                                            ops=ops)
                if ops:
                    save_file({k: v.contiguous() for k, v in ops.items()}, str(od / f"{tag}.ops.bf16.safetensors"))
                save_file({"emb": emb.contiguous(), "outs": outs.contiguous(), "logits": logits.contiguous(),
                           "local_outs": louts.contiguous(), "local_head_logits": llogits.contiguous()},
                          str(od / f"{tag}.bf16.safetensors"))
            print(f"{role} {name}: S={s} T={t} {time.time() - t0:.1f}s", flush=True)
        del model


if __name__ == "__main__":
    main()
