# MedGemma 4B on Tenstorrent p150a: accuracy

Port verdict: **FAIL**. `accurate`: 1 PASS, 7 FAIL; `fast`: 8 FAIL. This is the first complete run of the check, of the code before the fix described below, and it stays the verdict. This release ships the fixed code; its separate measurement is in the post-fix section below.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-17, port code at `e8b8c18`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data.
- Metrics by type: agreement: `medqa_answer_agreement`, `vqa_rad_answer_agreement`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `e8b8c18`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

`fast` uses bfloat8_b (bfp8) weights, LM head and KV cache, which are less precise than bf16 by design. A `fast` row outside the bf16 envelope keeps its FAIL; the note says whether `accurate` passes the same row.

`accurate` also misses rows, although it uses bf16 weights. After this run the cause was found: four precision settings of the `accurate` profile that were left at library defaults. This release fixes them (sections below).

## `accurate` profile

1 PASS, 7 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | medqa_answer_agreement | 0.96 | 0.04 | 0.03 | 0.046 | PASS |  |
| gate | vqa_rad_answer_agreement | 0.87 | 0.13 | 0.06 | 0.091 | FAIL | outside the bf16 envelope |
| heldout | medqa_answer_agreement | 0.92 | 0.08 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| heldout | vqa_rad_answer_agreement | 0.81 | 0.19 | 0.1 | 0.151 | FAIL | outside the bf16 envelope |
| gate-1.5 | medqa_answer_agreement | 0.9 | 0.1 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| gate-1.5 | vqa_rad_answer_agreement | 0.59 | 0.41 | 0.16 | 0.241 | FAIL | outside the bf16 envelope |
| heldout-1.5 | medqa_answer_agreement | 0.89 | 0.11 | 0.02 | 0.031 | FAIL | outside the bf16 envelope |
| heldout-1.5 | vqa_rad_answer_agreement | 0.65 | 0.35 | 0.18 | 0.271 | FAIL | outside the bf16 envelope |

## `fast` profile

8 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | medqa_answer_agreement | 0.92 | 0.08 | 0.03 | 0.046 | FAIL | outside the bf16 envelope (by design: bfloat8_b (bfp8) weights, LM head and KV cache); `accurate` passes this row |
| gate | vqa_rad_answer_agreement | 0.82 | 0.18 | 0.06 | 0.091 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout | medqa_answer_agreement | 0.93 | 0.07 | 0 | 0.001 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout | vqa_rad_answer_agreement | 0.81 | 0.19 | 0.1 | 0.151 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate-1.5 | medqa_answer_agreement | 0.9 | 0.1 | 0 | 0.001 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate-1.5 | vqa_rad_answer_agreement | 0.57 | 0.43 | 0.16 | 0.241 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout-1.5 | medqa_answer_agreement | 0.89 | 0.11 | 0.02 | 0.031 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout-1.5 | vqa_rad_answer_agreement | 0.64 | 0.36 | 0.18 | 0.271 | FAIL | outside the bf16 envelope; `accurate` misses this row too |

## What caused the misses, and the fix

The `accurate` profile set bf16 weights and high-fidelity matrix multiplies, but it left four defaults of the tt-metal model library (tt_transformers) in place. Each one lost a little precision, and the losses added up from layer to layer, while the prompt was read as much as while new words were generated. The four:

1. The GELU activation inside every MLP block ran as a fast approximation (a lookup table with six segments) instead of the tanh formula the model specifies.
2. Intermediate results inside each decoder layer (the attention query while reading the prompt, the attention output projection, the gated MLP product and the MLP down projection) were stored in an 8-bit block format (bfloat8_b) instead of bf16.
3. The decoder's RMSNorm layers ran at a lower math fidelity (HiFi2).
4. The LM head, which turns the last hidden state into a score for every word, ran at HiFi2 without fp32 accumulation.

The fix sets these four, and the attention of each decode step, to bf16 and HiFi4 with fp32 accumulation in `accurate`; `fast` is unchanged. It applies to the whole package (Python API, server and scripts). On the same test prompts, fed the fp32 output of the layer before, each decoder layer of the fixed code now differs from fp32 about as much as the bf16 CPU reference does. Evidence: [`rootcause/README.md`](../packaging/evidence/p150/wavefive-r7-9700x/rootcause/README.md).

## Post-fix measurement (separate, not the verdict)

After the run above, the cause of the misses was found and fixed (see [What caused the misses, and the fix](#what-caused-the-misses-and-the-fix)). The fixed code then went through the same check once more: the same steps, reference manifest, fp32 and bf16 references, factor and floors, scored 2026-12-17 with the code at `bd0f71c` ([`cleanroom-v2/results.2026-12-17-fix.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.2026-12-17-fix.json)). It is a second, separate measurement, so it does not replace the verdict above. Its own result: **FAIL**.

| post-fix profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 8 | 6 | 2 | 0 | 0 | 0 |
| `fast` | 8 | 0 | 8 | 0 | 0 | 0 |

- post-fix `accurate`, heldout, medqa_answer_agreement: device vs fp32 0.99, d_device 0.01 > bound 0.001 (e_ref 0): **FAIL**.
- post-fix `accurate`, gate-1.5, medqa_answer_agreement: device vs fp32 0.99, d_device 0.01 > bound 0.001 (e_ref 0): **FAIL**.
- post-fix `fast`: not changed by the fix. Its outputs are byte-identical to the first run's (the same sha256 of every output file in both results files), so its 8 rows are the same as above.
- The fix was found by studying 12 rows of the `heldout` and `heldout-1.5` splits on which the p150a's answer had differed from fp32 (MedGemma-4B: MedQA rows 75, 323 and 477, VQA-RAD rows 83, 179 and 261; MedGemma 1.5: MedQA rows 49, 282 and 284, VQA-RAD rows 3, 13 and 56). Those two splits are therefore not an independent check of the fix, and the pooled task-accuracy rows below include those 12 rows. The `gate` and `gate-1.5` splits were never used to find it. On the splits that were not used to find the fix (`gate`, `gate-1.5`), post-fix `accurate` passes 3 of 4 rows.
- Each of the two `accurate` rows that still miss differs from fp32 on one MedQA question out of 100. On both rows the bf16 CPU reference agrees with fp32 on every question, so `e_ref` is 0 and the bound is the floor alone. On both questions fp32's two best answers are nearly tied.

### `accurate` profile, post-fix

6 PASS, 2 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | medqa_answer_agreement | 0.99 | 0.01 | 0.03 | 0.046 | PASS |  |
| gate | vqa_rad_answer_agreement | 0.93 | 0.07 | 0.06 | 0.091 | PASS |  |
| heldout | medqa_answer_agreement | 0.99 | 0.01 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| heldout | vqa_rad_answer_agreement | 0.91 | 0.09 | 0.1 | 0.151 | PASS |  |
| gate-1.5 | medqa_answer_agreement | 0.99 | 0.01 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| gate-1.5 | vqa_rad_answer_agreement | 0.82 | 0.18 | 0.16 | 0.241 | PASS |  |
| heldout-1.5 | medqa_answer_agreement | 1 | 0 | 0.02 | 0.031 | PASS |  |
| heldout-1.5 | vqa_rad_answer_agreement | 0.81 | 0.19 | 0.18 | 0.271 | PASS |  |

### `fast` profile, post-fix

8 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | medqa_answer_agreement | 0.92 | 0.08 | 0.03 | 0.046 | FAIL | outside the bf16 envelope |
| gate | vqa_rad_answer_agreement | 0.82 | 0.18 | 0.06 | 0.091 | FAIL | outside the bf16 envelope |
| heldout | medqa_answer_agreement | 0.93 | 0.07 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| heldout | vqa_rad_answer_agreement | 0.81 | 0.19 | 0.1 | 0.151 | FAIL | outside the bf16 envelope |
| gate-1.5 | medqa_answer_agreement | 0.9 | 0.1 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| gate-1.5 | vqa_rad_answer_agreement | 0.57 | 0.43 | 0.16 | 0.241 | FAIL | outside the bf16 envelope |
| heldout-1.5 | medqa_answer_agreement | 0.89 | 0.11 | 0.02 | 0.031 | FAIL | outside the bf16 envelope |
| heldout-1.5 | vqa_rad_answer_agreement | 0.64 | 0.36 | 0.18 | 0.271 | FAIL | outside the bf16 envelope |

## Speed cost of the fix

The fix makes `accurate` slower. p50 on the p150a, before (the earlier `accurate` settings, measured 2026-12-11) -> after (the fixed code, measured 2026-12-17); the speed table at the top of the README shows the fixed code:

| `accurate`, p50 | MedGemma-4B | MedGemma-1.5-4B |
| --- | --- | --- |
| Decode, one token, traced | 29.8 -> 32.2 ms (+8.2%) | 29.6 -> 32.1 ms (+8.4%) |
| Decode, one token, untraced | 30.5 -> 33.4 ms (+9.5%) | 30.5 -> 33.1 ms (+8.5%) |
| Prefill, 295-token image prompt | 85.5 -> 89.1 ms (+4.2%) | 84.1 -> 88.5 ms (+5.3%) |
| Prefill, text prompt | 63.7 -> 66.1 ms (+3.7%) | 62.7 -> 65.9 ms (+5.0%) |
| Vision tower and projector, one image | 271.9 -> 272.5 ms (+0.2%) | 271.8 -> 272.3 ms (+0.2%) |
| Time to first token, Python, image prompt | 375.7 -> 379.9 ms (+1.1%) | 375.7 -> 379.3 ms (+0.9%) |
| Python call, chest X-ray, 8 new tokens | 639.6 -> 659.6 ms (+3.1%) | 639.2 -> 667.8 ms (+4.5%) |
| Served `POST /predict`, chest X-ray, 8 new tokens | 650.7 -> 670.0 ms (+3.0%) | 645.9 -> 666.5 ms (+3.2%) |

Sources: [`speed/p150_accurate.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/speed/p150_accurate.jsonl), [`accurate-fix-2026-12-17/speed/p150_accurate.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/p150_accurate.jsonl), [`speed/medgemma-1.5-4b-it/p150_accurate.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/speed/medgemma-1.5-4b-it/p150_accurate.jsonl), [`accurate-fix-2026-12-17/speed/medgemma-1.5-4b-it/p150_accurate.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/medgemma-1.5-4b-it/p150_accurate.jsonl). `fast` was not changed by the fix.

## Task accuracy (context only)

**Task accuracy vs ground truth (context, not the v2 verdict). The clean-room v2 verdict (cleanroom-v2/results.json) is unchanged; no task result is a gate.** Accuracy check v2 measures agreement with the same model in fp32 on a CPU, not clinical accuracy. This table counts how often each arm's answer is right against the dataset's own answers: fp32 and bf16 on the CPU, and the p150a. The method was registered in the [task-accuracy addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_2_TASK_ADDENDUM.md) before any task score was computed. A cell gives the p150a's accuracy in %, then D = p150a minus fp32 in percentage points with its paired-bootstrap 95% CI, then the label. The label rule, as the results file records it: `task parity iff CI of device-fp32 within [-T, +T], T = max(1.5*|bf16-fp32|, 0.02)`.

Primary rows (the `gate` and `heldout` splits pooled):

| model | metric | profile | N | fp32 % | bf16 % | first run | post-fix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MedGemma-4B | MedQA | `accurate` | 200 | 56.5 | 56.0 | 54.5, -2.0 [-4.5, 0.0], not shown | 56.5, 0.0 [-1.5, +1.5], parity |
| MedGemma-4B | MedQA | `fast` | 200 | 56.5 | 56.0 | 53.5, -3.0 [-6.5, 0.0], not shown | 53.5, -3.0 [-6.5, 0.0], not shown |
| MedGemma-4B | VQA-RAD closed | `accurate` | 102 | 60.8 | 62.7 | 58.8, -2.0 [-7.8, +2.9], not shown | 61.8, +1.0 [-3.9, +5.9], not shown |
| MedGemma-4B | VQA-RAD closed | `fast` | 102 | 60.8 | 62.7 | 62.7, +2.0 [-4.9, +8.8], not shown | 62.7, +2.0 [-4.9, +8.8], not shown |
| MedGemma-4B | VQA-RAD open, exact match | `accurate` | 98 | 22.4 | 23.5 | 21.4, -1.0 [-4.1, +2.0], not shown | 22.4, 0.0 [0.0, 0.0], parity |
| MedGemma-4B | VQA-RAD open, exact match | `fast` | 98 | 22.4 | 23.5 | 24.5, +2.0 [-3.1, +7.1], not shown | 24.5, +2.0 [-3.1, +7.1], not shown |
| MedGemma-4B | VQA-RAD open, token F1 | `accurate` | 98 | 33.2 | 34.3 | 30.5, -2.7 [-6.9, +1.0], not shown | 33.2, -0.0 [-0.1, 0.0], parity |
| MedGemma-4B | VQA-RAD open, token F1 | `fast` | 98 | 33.2 | 34.3 | 35.1, +1.8 [-2.7, +6.9], not shown | 35.1, +1.8 [-2.7, +6.9], not shown |
| MedGemma-1.5-4B | MedQA | `accurate` | 200 | 52.5 | 53.0 | 50.5, -2.0 [-6.0, +2.0], not shown | 52.0, -0.5 [-1.5, 0.0], parity |
| MedGemma-1.5-4B | MedQA | `fast` | 200 | 52.5 | 53.0 | 51.0, -1.5 [-6.0, +3.0], not shown | 51.0, -1.5 [-6.0, +3.0], not shown |
| MedGemma-1.5-4B | VQA-RAD closed | `accurate` | 102 | 45.1 | 48.0 | 42.2, -2.9 [-9.8, +3.9], not shown | 49.0, +3.9 [0.0, +8.8], not shown |
| MedGemma-1.5-4B | VQA-RAD closed | `fast` | 102 | 45.1 | 48.0 | 42.2, -2.9 [-8.8, +2.9], not shown | 42.2, -2.9 [-8.8, +2.9], not shown |
| MedGemma-1.5-4B | VQA-RAD open, exact match | `accurate` | 98 | 14.3 | 15.3 | 11.2, -3.1 [-8.2, +1.0], not shown | 14.3, 0.0 [0.0, 0.0], parity |
| MedGemma-1.5-4B | VQA-RAD open, exact match | `fast` | 98 | 14.3 | 15.3 | 11.2, -3.1 [-7.1, 0.0], not shown | 11.2, -3.1 [-7.1, 0.0], not shown |
| MedGemma-1.5-4B | VQA-RAD open, token F1 | `accurate` | 98 | 28.1 | 31.1 | 25.1, -3.0 [-6.9, +0.7], not shown | 29.5, +1.4 [-0.6, +4.0], parity |
| MedGemma-1.5-4B | VQA-RAD open, token F1 | `fast` | 98 | 28.1 | 31.1 | 23.2, -5.0 [-9.0, -1.3], not shown | 23.2, -5.0 [-9.0, -1.3], not shown |

Per split:

| model | split | metric | profile | N | fp32 % | bf16 % | first run | post-fix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MedGemma-4B | gate | MedQA | `accurate` | 100 | 50.0 | 49.0 | 49.0, -1.0 [-3.0, 0.0], not shown | 49.0, -1.0 [-3.0, 0.0], not shown |
| MedGemma-4B | heldout | MedQA | `accurate` | 100 | 63.0 | 63.0 | 60.0, -3.0 [-8.0, +1.0], not shown | 64.0, +1.0 [0.0, +3.0], not shown |
| MedGemma-4B | gate | MedQA | `fast` | 100 | 50.0 | 49.0 | 45.0, -5.0 [-10.0, -1.0], not shown | 45.0, -5.0 [-10.0, -1.0], not shown |
| MedGemma-4B | heldout | MedQA | `fast` | 100 | 63.0 | 63.0 | 62.0, -1.0 [-6.0, +3.0], not shown | 62.0, -1.0 [-6.0, +3.0], not shown |
| MedGemma-4B | gate | VQA-RAD closed | `accurate` | 49 | 69.4 | 71.4 | 67.3, -2.0 [-10.2, +6.1], not shown | 69.4, 0.0 [-6.1, +6.1], not shown |
| MedGemma-4B | heldout | VQA-RAD closed | `accurate` | 53 | 52.8 | 54.7 | 50.9, -1.9 [-9.4, +3.8], not shown | 54.7, +1.9 [-5.7, +9.4], not shown |
| MedGemma-4B | gate | VQA-RAD closed | `fast` | 49 | 69.4 | 71.4 | 71.4, +2.0 [-10.2, +14.3], not shown | 71.4, +2.0 [-10.2, +14.3], not shown |
| MedGemma-4B | heldout | VQA-RAD closed | `fast` | 53 | 52.8 | 54.7 | 54.7, +1.9 [-3.8, +9.4], not shown | 54.7, +1.9 [-3.8, +9.4], not shown |
| MedGemma-4B | gate | VQA-RAD open, exact match | `accurate` | 51 | 23.5 | 23.5 | 21.6, -2.0 [-5.9, 0.0], not shown | 23.5, 0.0 [0.0, 0.0], parity |
| MedGemma-4B | heldout | VQA-RAD open, exact match | `accurate` | 47 | 21.3 | 23.4 | 21.3, 0.0 [-6.4, +6.4], not shown | 21.3, 0.0 [0.0, 0.0], parity |
| MedGemma-4B | gate | VQA-RAD open, exact match | `fast` | 51 | 23.5 | 23.5 | 23.5, 0.0 [-5.9, +5.9], not shown | 23.5, 0.0 [-5.9, +5.9], not shown |
| MedGemma-4B | heldout | VQA-RAD open, exact match | `fast` | 47 | 21.3 | 23.4 | 25.5, +4.3 [-4.3, +12.8], not shown | 25.5, +4.3 [-4.3, +12.8], not shown |
| MedGemma-4B | gate | VQA-RAD open, token F1 | `accurate` | 51 | 34.0 | 34.0 | 29.7, -4.2 [-9.8, 0.0], not shown | 34.0, 0.0 [0.0, 0.0], parity |
| MedGemma-4B | heldout | VQA-RAD open, token F1 | `accurate` | 47 | 32.4 | 34.6 | 31.3, -1.1 [-7.7, +5.1], not shown | 32.4, -0.0 [-0.1, 0.0], parity |
| MedGemma-4B | gate | VQA-RAD open, token F1 | `fast` | 51 | 34.0 | 34.0 | 33.0, -1.0 [-6.9, +4.9], not shown | 33.0, -1.0 [-6.9, +4.9], not shown |
| MedGemma-4B | heldout | VQA-RAD open, token F1 | `fast` | 47 | 32.4 | 34.6 | 37.3, +4.9 [-2.3, +13.6], not shown | 37.3, +4.9 [-2.3, +13.6], not shown |
| MedGemma-1.5-4B | gate-1.5 | MedQA | `accurate` | 100 | 47.0 | 47.0 | 41.0, -6.0 [-12.0, -1.0], not shown | 46.0, -1.0 [-3.0, 0.0], not shown |
| MedGemma-1.5-4B | heldout-1.5 | MedQA | `accurate` | 100 | 58.0 | 59.0 | 60.0, +2.0 [-3.0, +8.0], not shown | 58.0, 0.0 [0.0, 0.0], parity |
| MedGemma-1.5-4B | gate-1.5 | MedQA | `fast` | 100 | 47.0 | 47.0 | 41.0, -6.0 [-12.0, 0.0], not shown | 41.0, -6.0 [-12.0, 0.0], not shown |
| MedGemma-1.5-4B | heldout-1.5 | MedQA | `fast` | 100 | 58.0 | 59.0 | 61.0, +3.0 [-3.0, +9.0], not shown | 61.0, +3.0 [-3.0, +9.0], not shown |
| MedGemma-1.5-4B | gate-1.5 | VQA-RAD closed | `accurate` | 49 | 40.8 | 46.9 | 42.9, +2.0 [-8.2, +12.2], not shown | 46.9, +6.1 [0.0, +14.3], not shown |
| MedGemma-1.5-4B | heldout-1.5 | VQA-RAD closed | `accurate` | 53 | 49.1 | 49.1 | 41.5, -7.5 [-17.0, 0.0], not shown | 50.9, +1.9 [-3.8, +9.4], not shown |
| MedGemma-1.5-4B | gate-1.5 | VQA-RAD closed | `fast` | 49 | 40.8 | 46.9 | 38.8, -2.0 [-12.2, +8.2], not shown | 38.8, -2.0 [-12.2, +8.2], not shown |
| MedGemma-1.5-4B | heldout-1.5 | VQA-RAD closed | `fast` | 53 | 49.1 | 49.1 | 45.3, -3.8 [-11.3, +3.8], not shown | 45.3, -3.8 [-11.3, +3.8], not shown |
| MedGemma-1.5-4B | gate-1.5 | VQA-RAD open, exact match | `accurate` | 51 | 15.7 | 15.7 | 15.7, 0.0 [-5.9, +5.9], not shown | 15.7, 0.0 [0.0, 0.0], parity |
| MedGemma-1.5-4B | heldout-1.5 | VQA-RAD open, exact match | `accurate` | 47 | 12.8 | 14.9 | 6.4, -6.4 [-14.9, 0.0], not shown | 12.8, 0.0 [0.0, 0.0], parity |
| MedGemma-1.5-4B | gate-1.5 | VQA-RAD open, exact match | `fast` | 51 | 15.7 | 15.7 | 13.7, -2.0 [-5.9, 0.0], not shown | 13.7, -2.0 [-5.9, 0.0], not shown |
| MedGemma-1.5-4B | heldout-1.5 | VQA-RAD open, exact match | `fast` | 47 | 12.8 | 14.9 | 8.5, -4.3 [-10.6, 0.0], not shown | 8.5, -4.3 [-10.6, 0.0], not shown |
| MedGemma-1.5-4B | gate-1.5 | VQA-RAD open, token F1 | `accurate` | 51 | 31.4 | 34.2 | 28.5, -2.9 [-6.5, +0.4], not shown | 32.7, +1.3 [0.0, +3.9], parity |
| MedGemma-1.5-4B | heldout-1.5 | VQA-RAD open, token F1 | `accurate` | 47 | 24.6 | 27.6 | 21.4, -3.2 [-10.3, +3.6], not shown | 26.1, +1.5 [-2.2, +6.0], not shown |
| MedGemma-1.5-4B | gate-1.5 | VQA-RAD open, token F1 | `fast` | 51 | 31.4 | 34.2 | 26.4, -5.0 [-10.0, -0.5], not shown | 26.4, -5.0 [-10.0, -0.5], not shown |
| MedGemma-1.5-4B | heldout-1.5 | VQA-RAD open, token F1 | `fast` | 47 | 24.6 | 27.6 | 19.7, -5.0 [-11.7, +0.6], not shown | 19.7, -5.0 [-11.7, +0.6], not shown |

- First run: parity in 0 of 16 primary rows (`accurate` 0 of 8). Post-fix `accurate`: parity in 6 of 8. `fast` did not change: its outputs are byte-identical, so its rows are the same in both reports. Evidence: [`task-accuracy/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/task-accuracy/results.json), [`task-accuracy/post-fix-2026-12-17/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/task-accuracy/post-fix-2026-12-17/results.json).
- With 98 to 200 questions per row the confidence intervals span several percentage points, so "not shown" does not by itself mean the p150a is worse.
- Before the post-fix outputs were scored, the sha256 of every output file was committed in the [dated note](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_2_NOTE_2026-12-17.md). Scores of the fixed code against the dataset answers already existed then, from separate device test runs, so the note shows only that the files were fixed before this scoring read them.

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)
- [`cleanroom-v2/results.2026-12-17-fix.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.2026-12-17-fix.json)
- [`rootcause/README.md`](../packaging/evidence/p150/wavefive-r7-9700x/rootcause/README.md)
- [`speed/p150_accurate.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/speed/p150_accurate.jsonl)
- [`accurate-fix-2026-12-17/speed/p150_accurate.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/p150_accurate.jsonl)
- [`speed/medgemma-1.5-4b-it/p150_accurate.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/speed/medgemma-1.5-4b-it/p150_accurate.jsonl)
- [`accurate-fix-2026-12-17/speed/medgemma-1.5-4b-it/p150_accurate.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/medgemma-1.5-4b-it/p150_accurate.jsonl)
- [`task-accuracy/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/task-accuracy/results.json)
- [`task-accuracy/post-fix-2026-12-17/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/task-accuracy/post-fix-2026-12-17/results.json)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run needs this port installed in the tt-metal Python environment and a p150a. The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`. The references ran with torch `2.11.0+cpu`. All
three steps read the VQA-RAD and MedQA test splits, so fetch them first; both model checkpoints are needed.

```bash
uv pip install -e ".[eval]"
bash code/scripts/fetch_samples.sh     # the two test splits, into ${TT_MEDGEMMA_DATA:-~/.cache/tt_medgemma}; leave MEDGEMMA_SAMPLES unset
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python code/scripts/cleanroom_v2.py refs     # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device   # every profile on the p150a, then the scores
python code/scripts/cleanroom_v2.py score    # the verdicts again, from the saved outputs
```

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped: compare the ones you recompute with the sha256 values in the manifest.
