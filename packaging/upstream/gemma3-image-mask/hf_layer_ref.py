"""HF fp32 reference for decoder layer 0 on the VQA-RAD prompt, with and without the image mask (Mac CPU).

check_tt.py needs both references: the masked one is the committed golden `decoder.layer00`; the causal one is what
HF computes when `token_type_ids` is dropped, i.e. what unpatched tt-metal implements. The masked output is
recomputed here and must reproduce the golden before the causal output is trusted.
Writes $TT_MEDGEMMA_DATA/upstream/hf_layer00_{image,causal}.pt (HAI-DEF derivatives, never committed).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import Gemma3TextConfig  # noqa: E402
from transformers.models.gemma3 import modeling_gemma3 as hf  # noqa: E402

from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.tt.runtime import DATA  # noqa: E402
from tt_medgemma.weights import ARCH_4B, MEDGEMMA_4B_IT  # noqa: E402

SAMPLE = "vqa_rad_test_0000"
PREFIX = "language_model.model.layers.0."


def layer0():
    cfg = Gemma3TextConfig(**ARCH_4B["text_config"])
    cfg._attn_implementation = "eager"
    layer = hf.Gemma3DecoderLayer(cfg, 0).eval()
    index = json.loads(Path(hf_hub_download(MEDGEMMA_4B_IT.repo, "model.safetensors.index.json",
                                            revision=MEDGEMMA_4B_IT.revision)).read_text())["weight_map"]
    sd = {}
    for shard in {v for k, v in index.items() if k.startswith(PREFIX)}:
        with safe_open(hf_hub_download(MEDGEMMA_4B_IT.repo, shard, revision=MEDGEMMA_4B_IT.revision), "pt") as f:
            sd |= {k[len(PREFIX):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(PREFIX)}
    layer.load_state_dict(sd, strict=True)
    return cfg, layer


def main():
    cfg, layer = layer0()
    x = compare.golden(SAMPLE, "decoder.inputs_embeds").float()
    tt = compare.golden(SAMPLE, "input.token_type_ids")
    s = x.shape[1]
    pos = torch.arange(s).view(1, -1)
    rope = hf.Gemma3RotaryEmbedding(cfg)(x, pos, cfg.layer_types[0])
    kw = dict(config=cfg, inputs_embeds=x, attention_mask=torch.ones(1, s, dtype=torch.long),
              past_key_values=None, position_ids=pos)
    image = hf.create_masks_for_vision_model(**kw, block_sequence_ids=hf.get_block_sequence_ids_for_mask(tt))
    causal = hf.create_masks_for_generate(**kw)
    out = DATA / "upstream"
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for name, masks in (("image", image), ("causal", causal)):
            y = layer(x, position_embeddings=rope, attention_mask=masks[cfg.layer_types[0]], position_ids=pos)
            y = y[0] if isinstance(y, tuple) else y
            torch.save(y, out / f"hf_layer00_{name}.pt")
            m = compare.metric("decoder.layer00", y, compare.golden(SAMPLE, "decoder.layer00"))
            print(json.dumps({"hf_mask": name, "vs_golden_decoder.layer00": m.row()}), flush=True)
            if name == "image":
                assert m.pcc > 0.99999, "masked HF layer 0 must reproduce the committed golden"


if __name__ == "__main__":
    main()
