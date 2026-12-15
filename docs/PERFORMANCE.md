# Performance: MedGemma 4B on Tenstorrent p150a

Speed of this port on one Tenstorrent p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16,
Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). The text below is the speed section of the model card
(`tt-model.yaml`, `card.performance`), copied unchanged. File names in it are relative to
[`packaging/evidence/p150/wavefive-r7-9700x/`](../packaging/evidence/p150/wavefive-r7-9700x/).

## Precision profiles

The default profile is `fast`.

- `fast`: bfloat8_b weights, LM head and KV cache (one prefill, then KV-cache decode per token); vision matmuls at HiFi4 and decoder matmuls at HiFi2, with fp32 accumulation (decoder MLP fp16); vision LayerNorm accumulated in fp32.
- `accurate`: bf16 weights and KV cache (one prefill, then KV-cache decode per token); HiFi4 matmuls and prefill attention with fp32 accumulation, decode attention at HiFi2 without accumulation (gemma3 requires it on one device); vision LayerNorm accumulated in fp32.

## Speed on the p150a

Speed on the p150 (`code/scripts/speed_table.py`, 2026-12-11; warm; decode traced, vision tower and prefill
untraced; each device row ends in the host readback of its output; rows with an image alternate the sample and its
mirror image, so the vision-feature cache never skips the tower):

| fast profile, batch 1 | value |
|---|---|
| Vision tower + projector, device (one 896 x 896 image, 256 image tokens) | 270.1 ms (min 269.6 / max 270.4, n=10, untraced, p150) |
| Prefill, image prompt (VQA-RAD sample, 295 tokens; image features already computed) | 66.2 ms (min 66.1 / max 67.3, n=10, untraced, p150) |
| Prefill, text prompt (text sample) | 49.3 ms (min 49.0 / max 51.4, n=10, untraced, p150) |
| Decode, one token at batch 1 (KV cache) | 20.0 ms, 50.1 tok/s (min 19.6 / max 20.4, n=96, decode traced, p150) |
| Decode, one token at batch 1, untraced fallback (MEDGEMMA_DECODE_TRACE=0) | 24.1 ms, 41.6 tok/s (min 23.4 / max 27.4, n=96, untraced, p150) |
| Time to first token, Python `model(image, prompt, max_new_tokens=1)`, VQA-RAD sample (preprocess, tower, prefill, detokenize) | 355.5 ms (min 350.2 / max 357.4, n=10, decode traced, p150) |
| Python `model(...)`, chest X-ray sample, 8 new tokens | 550.4 ms (min 546.2 / max 554.5, n=10, decode traced, p150) |
| Served `POST /predict`, chest X-ray sample, 8 new tokens (client wall time) | 561.7 ms (min 559.3 / max 566.9, n=10, decode traced, p150) |

| accurate profile, batch 1 | value |
|---|---|
| Vision tower + projector, device (one 896 x 896 image, 256 image tokens) | 271.9 ms (min 271.5 / max 272.6, n=10, untraced, p150) |
| Prefill, image prompt (VQA-RAD sample, 295 tokens; image features already computed) | 85.5 ms (min 83.9 / max 86.5, n=10, untraced, p150) |
| Prefill, text prompt (text sample) | 63.7 ms (min 62.8 / max 64.4, n=10, untraced, p150) |
| Decode, one token at batch 1 (KV cache) | 29.8 ms, 33.6 tok/s (min 29.6 / max 30.4, n=96, decode traced, p150) |
| Decode, one token at batch 1, untraced fallback (MEDGEMMA_DECODE_TRACE=0) | 30.5 ms, 32.8 tok/s (min 30.2 / max 32.8, n=96, untraced, p150) |
| Time to first token, Python `model(image, prompt, max_new_tokens=1)`, VQA-RAD sample (preprocess, tower, prefill, detokenize) | 375.7 ms (min 374.7 / max 376.2, n=10, decode traced, p150) |
| Python `model(...)`, chest X-ray sample, 8 new tokens | 639.6 ms (min 637.0 / max 644.9, n=10, decode traced, p150) |
| Served `POST /predict`, chest X-ray sample, 8 new tokens (client wall time) | 650.7 ms (min 647.2 / max 656.4, n=10, decode traced, p150) |

The two decode rows come from one session, untraced and traced runs alternated (3 runs of 32 steps a side, A, B, A,
B), and both read back only the user's row of the logits. A traced step is 19.2 ms (`fast`) and 29.1 ms
(`accurate`) of device time, trace replay to completion, out of a 20.0 and 29.6 ms step
(`trace/decode_trace_*.jsonl`, event `timing`, one run of 64 steps); the rest is host work and the logits
readback. No device profile was taken, so what bounds the device time is not isolated.
