"""Golden capture: per-stage fp32 tensors from one prefill plus greedy per-step decode logits."""

import hashlib
import io

import torch

DECODE_STEPS = 8
TOPK = 32


def stage_modules(model):
    vt, lm = model.model.vision_tower, model.model.language_model
    mods = {"vision.embeddings": vt.embeddings}
    mods |= {f"vision.layer{i:02d}": l for i, l in enumerate(vt.encoder.layers)}
    mods |= {"vision.post_layernorm": vt.post_layernorm, "mm_projector": model.model.multi_modal_projector}
    mods |= {f"decoder.layer{i:02d}": l for i, l in enumerate(lm.layers)}
    mods |= {"decoder.final_norm": lm.norm}
    return mods


@torch.inference_mode()
def capture(model, batch):
    captured = {}

    def hook(name):
        def fn(_m, args, kwargs, out):
            if name not in captured:
                captured[name] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        return fn

    def lm_pre(_m, args, kwargs):
        captured.setdefault("decoder.inputs_embeds", kwargs["inputs_embeds"].detach().clone())

    handles = [m.register_forward_hook(hook(n), with_kwargs=True) for n, m in stage_modules(model).items()]
    handles.append(model.model.language_model.register_forward_pre_hook(lm_pre, with_kwargs=True))
    out = model(**batch, use_cache=True)
    for h in handles:
        h.remove()

    logits = out.logits[0].float()
    top = logits.topk(TOPK, dim=-1)
    captured |= {"prefill.logits_last": logits[-1].clone(), "prefill.logits_topk_values": top.values, "prefill.logits_topk_indices": top.indices}
    if "token_type_ids" in batch:
        causal_only = {k: v for k, v in batch.items() if k != "token_type_ids"}
        captured["ablation.causal_image_mask.logits_last"] = model(**causal_only).logits[0, -1].float()

    past, tok, mask, steps = out.past_key_values, logits[-1].argmax().view(1, 1), batch["attention_mask"], []
    for _ in range(DECODE_STEPS):
        steps.append(int(tok))
        mask = torch.cat([mask, torch.ones_like(tok)], dim=1)
        o = model(input_ids=tok, attention_mask=mask, past_key_values=past, use_cache=True)
        step_logits = o.logits[0, -1].float()
        captured[f"decode.step{len(steps):02d}.logits"] = step_logits.clone()
        past, tok = o.past_key_values, step_logits.argmax().view(1, 1)
    captured["decode.greedy_tokens"] = torch.tensor(steps + [int(tok)])
    return captured


def serialize(t: torch.Tensor) -> bytes:
    buf = io.BytesIO()
    torch.save(t.detach().clone(), buf)  # clone: a view would serialize its whole base storage
    return buf.getvalue()


def write(base, golden_root, batch, captured, track_limit):
    entries = {}
    tensors = {f"input.{k}": v for k, v in batch.items()} | captured
    for name, t in tensors.items():
        raw = serialize(t)
        tier = "small" if len(raw) <= track_limit else "large"
        path = base / tier / f"{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        f = t.float()
        entries[name] = {"path": str(path.relative_to(golden_root)), "tracked": tier == "small", "bytes": len(raw),
                         "sha256": hashlib.sha256(raw).hexdigest(), "shape": list(t.shape), "dtype": str(t.dtype),
                         "mean": f.mean().item(), "std": f.std().item() if f.numel() > 1 else 0.0, "absmax": f.abs().max().item()}
    return entries
