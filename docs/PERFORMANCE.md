# Performance: MedGemma 4B on Tenstorrent p150a

Speed of this port on one Tenstorrent p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16,
Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). `fast` was measured on 2026-12-11; `accurate` on 2026-12-17 with the
row of commit `adfb639` (`accurate-fix-2026-12-17/`), with its speed before and after that change. The text below is the speed section of the model card
(`tt-model.yaml`, `card.performance`), copied unchanged. File names in it are relative to
[`packaging/evidence/p150/wavefive-r7-9700x/`](../packaging/evidence/p150/wavefive-r7-9700x/).

## Precision profiles

The default profile is `fast`.

- `fast`: bfloat8_b weights, LM head and KV cache (one prefill, then KV-cache decode per token); vision matmuls at HiFi4 and decoder matmuls at HiFi2, with fp32 accumulation (decoder MLP fp16); vision LayerNorm accumulated in fp32.
- `accurate`: bf16 weights, activations and KV cache (one prefill, then KV-cache decode per token); every matmul, attention (prefill and decode), decoder RMSNorm and the LM head at HiFi4 with fp32 accumulation; MLP GELU in its tanh form (gelu_pytorch_tanh); vision LayerNorm accumulated in fp32.

## Speed on the p150a

Speed on the p150 (`code/scripts/speed_table.py`; `fast` 2026-12-11, `accurate` 2026-12-17 with the `adfb639` row,
`accurate-fix-2026-12-17/speed/`; warm; decode traced, vision tower and prefill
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
| Vision tower + projector, device (one 896 x 896 image, 256 image tokens) | 272.5 ms (min 272.3 / max 273.1, n=10, untraced, p150) |
| Prefill, image prompt (VQA-RAD sample, 295 tokens; image features already computed) | 89.1 ms (min 88.0 / max 91.1, n=10, untraced, p150) |
| Prefill, text prompt (text sample) | 66.1 ms (min 65.5 / max 66.4, n=10, untraced, p150) |
| Decode, one token at batch 1 (KV cache) | 32.2 ms, 31.0 tok/s (min 32.0 / max 32.7, n=96, decode traced, p150) |
| Decode, one token at batch 1, untraced fallback (MEDGEMMA_DECODE_TRACE=0) | 33.4 ms, 29.9 tok/s (min 32.9 / max 34.2, n=96, untraced, p150) |
| Time to first token, Python `model(image, prompt, max_new_tokens=1)`, VQA-RAD sample (preprocess, tower, prefill, detokenize) | 379.9 ms (min 378.8 / max 382.2, n=10, decode traced, p150) |
| Python `model(...)`, chest X-ray sample, 8 new tokens | 659.6 ms (min 657.7 / max 662.1, n=10, decode traced, p150) |
| Served `POST /predict`, chest X-ray sample, 8 new tokens (client wall time) | 670.0 ms (min 666.9 / max 674.0, n=10, decode traced, p150) |

| accurate profile, p50 before (old row, 2026-12-11) -> after (adfb639 row, 2026-12-17) | MedGemma-4B | MedGemma-1.5-4B |
|---|---|---|
| Vision tower + projector, device (one 896 x 896 image, 256 image tokens) | 271.9 -> 272.5 ms (+0.2%) | 271.8 -> 272.3 ms (+0.2%) |
| Prefill, image prompt (VQA-RAD sample, 295 tokens; image features already computed) | 85.5 -> 89.1 ms (+4.2%) | 84.1 -> 88.5 ms (+5.3%) |
| Prefill, text prompt (text sample) | 63.7 -> 66.1 ms (+3.7%) | 62.7 -> 65.9 ms (+5.0%) |
| Decode, one token at batch 1 (KV cache) | 29.8 -> 32.2 ms (+8.2%) | 29.6 -> 32.1 ms (+8.4%) |
| Decode, one token at batch 1, untraced fallback (MEDGEMMA_DECODE_TRACE=0) | 30.5 -> 33.4 ms (+9.5%) | 30.5 -> 33.1 ms (+8.5%) |
| Time to first token, Python `model(image, prompt, max_new_tokens=1)`, VQA-RAD sample (preprocess, tower, prefill, detokenize) | 375.7 -> 379.9 ms (+1.1%) | 375.7 -> 379.3 ms (+0.9%) |
| Python `model(...)`, chest X-ray sample, 8 new tokens | 639.6 -> 659.6 ms (+3.1%) | 639.2 -> 667.8 ms (+4.5%) |
| Served `POST /predict`, chest X-ray sample, 8 new tokens (client wall time) | 650.7 -> 670.0 ms (+3.0%) | 645.9 -> 666.5 ms (+3.2%) |

The two decode rows come from one session, untraced and traced runs alternated (3 runs of 32 steps a side, A, B, A,
B), and both read back only the user's row of the logits. A traced step is 19.2 ms (`fast`) and 31.4 ms
(`accurate`) of device time, trace replay to completion, out of a 20.0 and 32.2 ms step
(`trace/decode_trace_fast.jsonl` and `accurate-fix-2026-12-17/trace/decode_trace_accurate.jsonl`, event `timing`,
one run of 64 steps); the rest is host work and the logits readback. The before/after table is the cost of the
2026-12-17 `accurate` row (bf16 activations, the tanh-form GELU, decoder RMSNorm, LM head and decode SDPA at HiFi4
with fp32 accumulation): about 2.4 ms per decoded token, of which about 2 ms is the LM head, and 3 to 5 % on
prefill; `fast` did not change. No device profile was taken, so what bounds the device time is not isolated.
