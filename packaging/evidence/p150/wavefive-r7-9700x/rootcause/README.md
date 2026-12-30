# Root cause of the accurate profile's drift from fp32 (WAVEFIVE p150a, 2026-12-17)

Clean-room v2 (`../cleanroom-v2/results.json`, port commit `e8b8c18`) failed 15 of 16 rows. This folder localizes
where the device's drift from fp32 entered and holds the evidence for the `accurate` row changed in `adfb639`. It
does not re-score anything: the v2 results stay as measured, and the next v2 run is a separate measurement.

## Method
- Samples: the first three MedQA and the first three VQA-RAD held-out rows (MedGemma-4B `heldout` split) where the
  v2 device answer differed from fp32 while bf16 CPU agreed: MedQA 75, 323, 477; VQA-RAD 83, 179, 261. For
  MedGemma-1.5-4B (`heldout-1.5`), chosen the same way: MedQA 49, 282, 284; VQA-RAD 3, 13, 56.
- `code/scripts/rootcause_cpu.py` (canonical host environment of GATES_V2_PREREG section 5, under `~/.ram.lock`):
  the fp32 reference's greedy tokens teacher-forced through upstream transformers in fp32 and in bf16 (the
  clean-room ref_bf16 and its kernel choice). It saves every decoder layer's output and the logits of every step,
  a bf16 "local" pass where each layer (and the final norm) is fed the fp32 output of the layer before, and, for the
  MedQA rows, the outputs of every op of layers 0, 12 and 18. Logs in `cpu/`; the tensors stay off the repo.
- `code/scripts/rootcause_device.py` (under `~/.p150.lock`) runs the same on the card: the served prefill (device
  vision, device embedding, image-block mask) with every layer read back, then KV decode of every later fp32 token
  with every layer's output at the decoded position read back (eager); each layer alone on the fp32 input; each
  op of layers 0, 12, 18 on the fp32 layer input; the final norm + LM head alone on the fp32 last-layer output.
  `--knob` applies one candidate change on top of the checkout's accurate row. `--bench` times prefill and traced
  decode. `code/scripts/rootcause_table.py` makes the summary tables below.
- Error of a hidden state: `||dev - fp32|| / ||fp32||` over the prompt rows (or one row), without Gemma3's outlier
  residual channel(s) (more than 5% of the energy; the final norm weight zeroes them). Logits: KL(fp32 || dev),
  1 - PCC, top-1 against fp32. Every number is the mean over the six samples.

## Where the error entered (old accurate row, commit `204edab`)
Per layer (MedGemma-4B, mean of 6 samples); "old" is `old_accurate_knobs/*.none.jsonl`, "new" is `new_accurate/`:

| layer | prefill chain, last row: old / new / bf16 | layer-local: old / new / bf16 | decode chain: old / new / bf16 |
|---|---|---|---|
| 0 | 0.0215 / 0.0046 / 0.0036 | 0.0355 / 0.0043 / 0.0041 | 0.0093 / 0.0049 / 0.0053 |
| 3 | 0.0357 / 0.0066 / 0.0062 | 0.0081 / 0.0031 / 0.0032 | 0.0154 / 0.0072 / 0.0068 |
| 6 | 0.0365 / 0.0076 / 0.0072 | 0.0099 / 0.0031 / 0.0031 | 0.0217 / 0.0082 / 0.0069 |
| 9 | 0.0616 / 0.0122 / 0.0115 | 0.0245 / 0.0035 / 0.0036 | 0.0491 / 0.0157 / 0.0096 |
| 12 | 0.1057 / 0.0171 / 0.0163 | 0.0426 / 0.0041 / 0.0043 | 0.0916 / 0.0226 / 0.0172 |
| 15 | 0.1435 / 0.0262 / 0.0257 | 0.0313 / 0.0045 / 0.0048 | 0.1363 / 0.0352 / 0.0289 |
| 18 | 0.1582 / 0.0334 / 0.0313 | 0.0327 / 0.0040 / 0.0042 | 0.1446 / 0.0424 / 0.0339 |
| 21 | 0.1868 / 0.0439 / 0.0454 | 0.0310 / 0.0043 / 0.0043 | 0.1478 / 0.0471 / 0.0406 |
| 24 | 0.2437 / 0.0499 / 0.0488 | 0.0215 / 0.0039 / 0.0040 | 0.1479 / 0.0461 / 0.0398 |
| 27 | 0.2552 / 0.0519 / 0.0512 | 0.0205 / 0.0037 / 0.0037 | 0.1709 / 0.0495 / 0.0440 |
| 30 | 0.2802 / 0.0547 / 0.0549 | 0.0225 / 0.0038 / 0.0040 | 0.2005 / 0.0512 / 0.0467 |
| 33 | 0.2772 / 0.0579 / 0.0612 | 0.0159 / 0.0038 / 0.0044 | 0.2070 / 0.0551 / 0.0500 |

The old row's error entered in every layer (each layer alone 1.9-11.8x bf16 CPU's, mean 6.1x) and in prefill as much
as in decode, so the decode SDPA was not the main source. The device vision features' error was at most 1.22x bf16
CPU's on 5 of 6 VQA samples and 1.6x on MedGemma-1.5 VQA-RAD row 3 (`embed` records, `dev_image` / `bf16_image`;
wording corrected 2026-12-31 to match the records). Per op on the fp32 layer input (MedQA rows):

| layer.op (fp32 layer input) | old accurate | old + MLP GELU fix (erf form) | old + bf16 activations | new accurate | bf16 CPU |
|---|---|---|---|---|---|
| L00.attn_norm | 0.0049 | 0.0049 | 0.0049 | 0.0027 | 0.0023 |
| L00.attn | 0.0139 | 0.0139 | 0.0057 | 0.0035 | 0.0032 |
| L00.pre_ff_norm | 0.0396 | 0.0396 | 0.0115 | 0.0049 | 0.0047 |
| L00.mlp | 0.0259 | 0.0240 | 0.0160 | 0.0050 | 0.0051 |
| L12.attn_norm | 0.0084 | 0.0084 | 0.0084 | 0.0024 | 0.0024 |
| L12.attn | 0.0160 | 0.0160 | 0.0122 | 0.0095 | 0.0056 |
| L12.mlp | 0.0799 | 0.0230 | 0.0790 | 0.0069 | 0.0071 |
| L12.post_ff_norm | 0.0699 | 0.0180 | 0.0685 | 0.0057 | 0.0048 |
| L18.attn_norm | 0.0137 | 0.0137 | 0.0137 | 0.0018 | 0.0017 |
| L18.attn | 0.0293 | 0.0293 | 0.0167 | 0.0090 | 0.0136 |
| L18.mlp | 0.0483 | 0.0178 | 0.0485 | 0.0061 | 0.0054 |
| L18.post_ff_norm | 0.0783 | 0.0279 | 0.0747 | 0.0064 | 0.0067 |

Four tt_transformers defaults the old row left in place:
1. MLP GELU: `gelu_pytorch_tanh` maps to `UnaryWithParam(GELU, 1.0)`, ttnn's fast-approximate 6-segment LUT
   (MLP output 9-11x bf16 CPU in layers 12 and 18).
2. Activations: with `TensorGroup.ACTIVATION` unset, prefill casts Q to bfloat8_b before SDPA, and the attention
   output projection, the gated MLP product and the down projection write bfloat8_b (`attention.py`, `mlp.py`:
   `activation_dtype or ttnn.bfloat8_b`).
3. Decoder RMSNorm at HiFi2 (`models/common/rmsnorm.py`): attention norm 2-8x on the same input.
4. LM head at HiFi2 without fp32 accumulation (`lm_head.py`): head-only max logit error 0.67 vs 0.14 (bf16 CPU).

## Candidates, one at a time and cumulative (old row + knob, commit `204edab`)
`old_accurate_knobs/medgemma-4b-it_heldout.<knob>.jsonl`; logits over 12 steps (3 MedQA + 9 VQA-RAD decode steps):

| knob | prefill L33 last-row err dev / bf16 | layer-local err ratio dev/bf16 mean (max) | decode L33 err dev / bf16 | logits KL dev / bf16 | 1-PCC dev / bf16 | top-1 = fp32 dev / bf16 | MedQA letter max err dev / bf16 | head-only max err dev / bf16 |
|---|---|---|---|---|---|---|---|---|
| none (old accurate) | 0.2772 / 0.0612 (4.53x) | 6.10 (12.80) | 0.2070 / 0.0500 (4.14x) | 0.9417 / 0.0329 | 0.01140 / 0.00075 | 6/12 / 12/12 | 8.84 / 0.68 | 0.670 / 0.138 |
| act_bf16 | 0.2174 / 0.0612 (3.55x) | 4.99 (12.21) | 0.1917 / 0.0500 (3.83x) | 0.4555 / 0.0329 | 0.00804 / 0.00075 | 7/12 / 12/12 | 3.32 / 0.68 | 0.670 / 0.138 |
| gelu_accurate (erf form) | 0.1705 / 0.0612 (2.79x) | 3.52 (10.24) | 0.0966 / 0.0500 (1.93x) | 0.4093 / 0.0329 | 0.00417 / 0.00075 | 9/12 / 12/12 | 5.59 / 0.68 | 0.670 / 0.138 |
| norm_hifi4 | 0.2769 / 0.0612 (4.53x) | 6.12 (12.80) | 0.2035 / 0.0500 (4.07x) | 0.7508 / 0.0329 | 0.01153 / 0.00075 | 7/12 / 12/12 | 5.79 / 0.68 | 0.680 / 0.138 |
| lmhead_hifi4 | 0.2772 / 0.0612 (4.53x) | 6.10 (12.80) | 0.2070 / 0.0500 (4.14x) | 0.9648 / 0.0329 | 0.01135 / 0.00075 | 6/12 / 12/12 | 9.01 / 0.68 | 0.307 / 0.138 |
| sdpa_decode_hifi4@256 | 0.2772 / 0.0612 (4.53x) | 6.10 (12.80) | 0.2082 / 0.0500 (4.16x) | 0.9501 / 0.0329 | 0.01153 / 0.00075 | 6/12 / 12/12 | 8.84 / 0.68 | 0.670 / 0.138 |
| gelu_accurate+act_bf16 | 0.0695 / 0.0612 (1.14x) | 1.49 (2.30) | 0.0718 / 0.0500 (1.44x) | 0.0157 / 0.0329 | 0.00137 / 0.00075 | 12/12 / 12/12 | 1.93 / 0.68 | 0.670 / 0.138 |
| + norm_hifi4 | 0.0613 / 0.0612 (1.00x) | 0.95 (1.07) | 0.0593 / 0.0500 (1.19x) | 0.0255 / 0.0329 | 0.00096 / 0.00075 | 12/12 / 12/12 | 0.57 / 0.68 | 0.680 / 0.138 |
| + lmhead_hifi4 | 0.0613 / 0.0612 (1.00x) | 0.95 (1.07) | 0.0593 / 0.0500 (1.19x) | 0.0271 / 0.0329 | 0.00091 / 0.00075 | 12/12 / 12/12 | 0.50 / 0.68 | 0.326 / 0.138 |
| + sdpa_decode_hifi4@256 | 0.0613 / 0.0612 (1.00x) | 0.95 (1.07) | 0.0557 / 0.0500 (1.12x) | 0.0259 / 0.0329 | 0.00082 / 0.00075 | 12/12 / 12/12 | 0.50 / 0.68 | 0.326 / 0.138 |
| new accurate (`adfb639`, GELU_TANH) | 0.0579 / 0.0612 (0.95x) | 0.94 (1.07) | 0.0551 / 0.0500 (1.10x) | 0.0236 / 0.0329 | 0.00078 / 0.00075 | 12/12 / 12/12 | 0.60 / 0.68 | 0.326 / 0.138 |

The errors compound: no single change goes below 2.8x, the GELU and the activations together reach 1.14x, the norms
bring every layer to bf16 CPU's level. ttnn's `GELU_TANH` (the tanh form `gelu_pytorch_tanh` names, computed in
fp32) was then preferred over the erf form: `erf_gelu_row/` is the same row with the erf form, run on the working tree just before `adfb639` (0.0613, 1.00x; 1-PCC
0.00082). Decode SDPA at HiFi4 + fp32 accumulation with the pinned 256-row k chunk ran eager and traced, also at a
1497-token prompt (`runs/decode_accurate_long_text.jsonl`), without the L1 clash that stopped it on ttsim before the chunk
was pinned; a 128-row chunk gave a similar result (`old_accurate_knobs/*_vqa.*@128.jsonl`).

MedGemma-1.5-4B, the same rows (`old_accurate_knobs/medgemma-1.5-4b-it_heldout-1.5.none.jsonl`, `new_accurate/`):

| row | prefill L33 last-row err dev / bf16 | layer-local ratio mean (max) | decode L33 err dev / bf16 | logits KL dev / bf16 | 1-PCC dev / bf16 | top-1 = fp32 dev / bf16 | MedQA letter max err dev / bf16 |
|---|---|---|---|---|---|---|---|
| old accurate | 0.3774 / 0.0814 (4.63x) | 6.32 (13.38) | 0.2409 / 0.0715 (3.37x) | 0.4306 / 0.0082 | 0.02284 / 0.00161 | 4/11 / 11/11 | 2.48 / 0.20 |
| new accurate | 0.1155 / 0.0814 (1.42x) | 0.93 (1.06) | 0.0899 / 0.0715 (1.26x) | 0.0220 / 0.0082 | 0.00293 / 0.00161 | 10/11 / 11/11 | 0.58 / 0.20 |

Every MedGemma-1.5 layer alone is at bf16 CPU's level, but the chained drift stays above it (1.42x at the last layer,
KL 2.7x), most of it from VQA-RAD row 13 (last-row error 0.29 vs 0.09; its step-2 token still differs from fp32, as
it did with the old row). Not localized further here.

## Speed (traced decode, `bench/`)
Median ms per decoded token over 64 steps after capture, and prefill ms (median of 3; the VQA-RAD prefill reuses the
first run's vision features), each config run 2-3 times in separate processes:

| row | decode ms/token | prefill ms, MedQA 323 (240 tokens) | prefill ms, VQA-RAD 83 (293 tokens) |
|---|---|---|---|
| old accurate | 29.86-30.00 | 66.5-72.4 | 87.0-87.4 |
| old + GELU + bf16 activations + norms | 30.34-30.53 | 68.0-69.5 | 89.8 |
| + LM head HiFi4 | 32.19-32.32 | 69.5-74.8 | 90.2-92.0 |
| + decode SDPA HiFi4 | 32.21-32.32 | 70.9-75.2 | 89.4-90.2 |
| new accurate (`adfb639`) | 32.09-32.31 | 68.8-70.3 | 89.2-90.4 |

Cost of the new row: decode +2.3 ms/token (+7.6%), about 2 ms of it the LM head; prefill +1-3 ms (within run noise).

## Checks on the new row (`adfb639`)
- trace = eager: `trace/decode_trace_accurate.jsonl` and `..._medgemma-1.5-4b-it.jsonl`, 92 of 92 replayed steps
  bitwise equal to eager for both checkpoints.
- `runs/decode_accurate_long_text.jsonl`: a 1497-token prompt (2048 rows) prefill and 3 decode steps; prefill logits
  PCC 0.99988 against fp32; the first token is a near tie in fp32 (margin 0.025) and comes out as the runner-up.
- `runs/decode_accurate_vqa.jsonl`: 8 decode steps of the VQA golden sample, greedy tokens equal to fp32.
- Every MedGemma-4B teacher-forced step of the 6 samples has fp32's top-1 (12/12, old row 6/12).

Not run here: the clean-room v2 evaluation of the new row (the Measure phase runs it), the N=100 e2e device tests,
the served smoke test and the card speed table.
