"""fp32 CPU goldens for two long prompts (I9): the sliding window (1024) truncates and the prefill pads past 1024.

  long_text      text only, 1500 tokens: every sliding layer drops the oldest keys for the last ~476 rows.
  long_image     ~1030 text tokens, then the vqa_rad_test_0000 image block (starts after position 1024), then a
                 question; the explicit local mask of patches/0001 and the bidirectional image block both apply
                 beyond the window. Its length pads to 1408 at 128-token granularity, which is not a multiple of
                 Blackhole's 512-row MLP prefill chunk (tt_transformers mlp.py prefill_len_cutoff).

Only the stages a teacher-forced check of decoder layers 0 (sliding) and 5 (global) reads are captured:
decoder.inputs_embeds, decoder.layer00, layer04 and layer05, plus the inputs. The forward stops after layer 5.
Tensors go to $TT_MEDGEMMA_DATA/goldens (local only); their entries are merged into the committed manifest.

    HF_HUB_CACHE=$DATA/weights HF_HUB_OFFLINE=1 TT_MEDGEMMA_DATA=$DATA python code/scripts/make_long_goldens.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from tt_medgemma.host.preprocess import encode  # noqa: E402
from tt_medgemma.reference.goldens import write  # noqa: E402
from tt_medgemma.reference.model import load_processor, load_reference  # noqa: E402
from tt_medgemma.tt.runtime import DATA  # noqa: E402
from tt_medgemma.weights import active  # noqa: E402

SPEC = active()
GOLDENS = ROOT / "code" / "tt_medgemma" / "tests" / "goldens" / SPEC.key / "manifest.json"
TENSORS = DATA / "goldens"
SAMPLES = ROOT / "code" / "tt_medgemma" / "samples"
LAYERS = {0: "decoder.layer00", 4: "decoder.layer04", 5: "decoder.layer05"}
TEXT_LEN = 1500
CONTEXT_LEN = 1040  # text tokens before the image block
QUESTION = "Given the case notes above, is there evidence of a pneumothorax on this image? Answer briefly."


class _Stop(Exception):
    pass


def context_words() -> list[str]:
    rows = pd.read_parquet(DATA / "medqa/data/test-00000-of-00001.parquet")["data"]
    return " ".join(r["Question"] for r in rows.iloc[:60]).split()


def fit(processor, build, target: int) -> tuple[list[dict], dict]:
    """The longest word prefix whose rendered prompt is at most `target` tokens."""
    words = context_words()
    lo, hi = 1, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if encode(processor, build(" ".join(words[:mid])))["input_ids"].shape[1] <= target:
            lo = mid
        else:
            hi = mid - 1
    msgs = build(" ".join(words[:lo]))
    return msgs, encode(processor, msgs)


@torch.inference_mode()
def capture(model, batch) -> dict:
    lm = model.model.language_model
    captured = {}

    def pre(_m, _args, kwargs):
        captured["decoder.inputs_embeds"] = kwargs["inputs_embeds"].detach().clone()

    def hook(i):
        def fn(_m, _args, out):
            captured[LAYERS[i]] = (out[0] if isinstance(out, tuple) else out).detach().clone()
            if i == max(LAYERS):
                raise _Stop
        return fn

    handles = [lm.register_forward_pre_hook(pre, with_kwargs=True)]
    handles += [lm.layers[i].register_forward_hook(hook(i)) for i in LAYERS]
    try:
        model(**batch, use_cache=False)
    except _Stop:
        pass
    finally:
        for h in handles:
            h.remove()
    return captured


def main():
    processor = load_processor(SPEC)
    image = Image.open(SAMPLES / "vqa_rad_test_0000.png").convert("RGB")
    sys_text = [{"role": "system", "content": [{"type": "text", "text": "You are a helpful medical assistant."}]}]

    def text_only(ctx):
        return sys_text + [{"role": "user", "content": [{"type": "text", "text": ctx + "\nSummarise the cases above."}]}]

    def with_image(ctx):
        return sys_text + [{"role": "user", "content": [{"type": "text", "text": ctx}, {"type": "image", "image": image},
                                                        {"type": "text", "text": QUESTION}]}]

    model = load_reference(SPEC, torch.float32)
    manifest = json.loads(GOLDENS.read_text())
    for name, build, target in (("long_text", text_only, TEXT_LEN), ("long_image", with_image, CONTEXT_LEN)):
        if name == "long_image":
            ctx_msgs, _ = fit(processor, lambda c: sys_text + [{"role": "user", "content": [{"type": "text", "text": c}]}],
                              target)
            msgs = with_image(ctx_msgs[-1]["content"][0]["text"])
            batch = encode(processor, msgs)
        else:
            msgs, batch = fit(processor, build, target)
        captured = capture(model, batch)
        manifest["samples"][name] = write(TENSORS / SPEC.key / name, TENSORS, batch, captured, 5 * 1024 * 1024)
        tt = batch.get("token_type_ids")
        first_image = int((tt[0] == 1).nonzero()[0]) if tt is not None and (tt == 1).any() else None
        print(name, "seq_len", batch["input_ids"].shape[1], "first image token", first_image, flush=True)
    GOLDENS.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {GOLDENS}")


if __name__ == "__main__":
    main()
