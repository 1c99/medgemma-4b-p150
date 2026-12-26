**Research use only. Not a medical device. Not for diagnosis or treatment.**

# MedGemma 4B on Tenstorrent p150a

Google's MedGemma 4B vision-language model (`google/medgemma-4b-it`) running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/medgemma-4b-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/medgemma-4b-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Answers one text prompt with at most one medical image (8-bit PNG or JPEG, resized to 896 x 896): a SigLIP image encoder, a projector and a 34-layer Gemma 3 decoder, greedy decoding.
- Runs the TTNN port on the p150a (`tt`) or the fp32 PyTorch reference on any CPU (`cpu_fp32`), in two precision profiles: `fast` (bfloat8_b weights, the default) and `accurate` (bf16 weights, HiFi4 matmuls).
- Serves `POST /predict`, a non-streaming subset of `POST /v1/chat/completions`, `GET /health` and `GET /info` with FastAPI.
- Also runs MedGemma-1.5-4B (`google/medgemma-1.5-4b-it`) with `MEDGEMMA_MODEL=medgemma-1.5-4b-it`, with the same request and response fields.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Vision tower and projector, one image (p50, N=10) | 270.1 | 272.5 | ms |
| Prefill, 295-token image prompt (p50, N=10) | 66.2 | 89.1 | ms |
| Decode, one token, traced (p50, N=96) | 20.0 | 32.2 | ms |
| Time to first token, Python `model(...)`, image prompt (p50, N=10) | 355.5 | 379.9 | ms |
| Served `POST /predict`, chest X-ray, 8 new tokens, client wall (p50, N=10) | 561.7 | 670.0 | ms |
| MedGemma-1.5-4B decode, one token, traced (p50, N=96) | 19.9 | 32.1 | ms |

Source: [`accurate-fix-2026-12-17/speed/medgemma-1.5-4b-it/p150_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/medgemma-1.5-4b-it/p150_accurate.jsonl), [`accurate-fix-2026-12-17/speed/p150_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/p150_accurate.jsonl), [`speed/medgemma-1.5-4b-it/p150_fast.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/medgemma-1.5-4b-it/p150_fast.jsonl), [`speed/p150_fast.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/p150_fast.jsonl) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/medgemma-4b-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.** On a p150a, first set up tt-metal `18b718f8` and its `python_env` ([PYTHON.md](PYTHON.md#on-a-p150a-tt-backend); it has `ttnn` and `torch`, and `uv` but no `pip`). Without a card, follow [PYTHON.md](PYTHON.md#on-any-machine-cpu_fp32-backend-no-card) instead: this package does not declare `torch`.

```bash
export TT_METAL_HOME=$HOME/tt-metal TT_DISPATCH_CORE_TYPE=worker && source $TT_METAL_HOME/python_env/bin/activate
git clone https://github.com/1c99/medgemma-4b-p150 && cd medgemma-4b-p150
uv pip install -e ".[server]"
hf auth login    # an account that accepted the google/medgemma-4b-it terms
```

**Run.**

```python
import os; os.environ.setdefault("TT_DISPATCH_CORE_TYPE", "worker")   # a p150a needs worker dispatch
from tt_medgemma import MedGemma

with MedGemma.from_pretrained(device_id=0) as model:     # backend="cpu_fp32" without a p150a
    out = model("is there evidence of an aortic aneurysm?\nAnswer with a single word or short phrase.",
                image="code/tt_medgemma/samples/vqa_rad_test_0000.png",
                system="You are an expert radiologist.", max_new_tokens=8)
print(out.to_dict())
```

**Serve.**

```bash
MEDGEMMA_BACKEND=tt MEDGEMMA_PROFILE=fast TT_DISPATCH_CORE_TYPE=worker \
  python -m uvicorn --port 20000 --lifespan on tt_medgemma.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 8 | 1 | 7 | 0 | 0 | 0 |
| `fast` | 8 | 0 | 8 | 0 | 0 | 0 |

Port verdict: **FAIL** (one failed row makes the port FAIL). Scored on 2026-12-17 on the test PC's p150a, code at `e8b8c18`. This is the first complete run of the check, of the code before the fix described below, and it stays the verdict. This release ships the fixed code; its separate measurement is in the post-fix section below.

Rows that did not pass:

- `accurate`, gate, vqa_rad_answer_agreement: device vs fp32 0.87, d_device 0.13 > bound 0.091 (e_ref 0.06): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout, medqa_answer_agreement: device vs fp32 0.92, d_device 0.08 > bound 0.001 (e_ref 0): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout, vqa_rad_answer_agreement: device vs fp32 0.81, d_device 0.19 > bound 0.151 (e_ref 0.1): **FAIL**, outside the bf16 envelope.
- `accurate`, gate-1.5, medqa_answer_agreement: device vs fp32 0.9, d_device 0.1 > bound 0.001 (e_ref 0): **FAIL**, outside the bf16 envelope.
- `accurate`, gate-1.5, vqa_rad_answer_agreement: device vs fp32 0.59, d_device 0.41 > bound 0.241 (e_ref 0.16): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout-1.5, medqa_answer_agreement: device vs fp32 0.89, d_device 0.11 > bound 0.031 (e_ref 0.02): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout-1.5, vqa_rad_answer_agreement: device vs fp32 0.65, d_device 0.35 > bound 0.271 (e_ref 0.18): **FAIL**, outside the bf16 envelope.
- `fast`, gate, medqa_answer_agreement: device vs fp32 0.92, d_device 0.08 > bound 0.046 (e_ref 0.03): **FAIL**, outside the bf16 envelope (by design: bfloat8_b (bfp8) weights, LM head and KV cache); `accurate` passes this row.
- `fast`, gate, vqa_rad_answer_agreement: device vs fp32 0.82, d_device 0.18 > bound 0.091 (e_ref 0.06): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout, medqa_answer_agreement: device vs fp32 0.93, d_device 0.07 > bound 0.001 (e_ref 0): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout, vqa_rad_answer_agreement: device vs fp32 0.81, d_device 0.19 > bound 0.151 (e_ref 0.1): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate-1.5, medqa_answer_agreement: device vs fp32 0.9, d_device 0.1 > bound 0.001 (e_ref 0): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate-1.5, vqa_rad_answer_agreement: device vs fp32 0.57, d_device 0.43 > bound 0.241 (e_ref 0.16): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout-1.5, medqa_answer_agreement: device vs fp32 0.89, d_device 0.11 > bound 0.031 (e_ref 0.02): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout-1.5, vqa_rad_answer_agreement: device vs fp32 0.64, d_device 0.36 > bound 0.271 (e_ref 0.18): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.

`fast` uses bfloat8_b (bfp8) weights, LM head and KV cache, which are less precise than bf16 by design, so its rows can fall outside the bf16 envelope. Its agreement with fp32 is the `device vs fp32` value.

`accurate` also misses rows, although it uses bf16 weights. After this run the cause was found: four precision settings of the `accurate` profile that were left at library defaults. This release fixes them (sections below).

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `e8b8c18`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

### What caused the misses, and the fix

The `accurate` profile set bf16 weights and high-fidelity matrix multiplies, but it left four defaults of the tt-metal model library (tt_transformers) in place. Each one lost a little precision, and the losses added up from layer to layer, while the prompt was read as much as while new words were generated. The four: (1) The GELU activation inside every MLP block ran as a fast approximation (a lookup table with six segments) instead of the tanh formula the model specifies. (2) Intermediate results inside each decoder layer (the attention query while reading the prompt, the attention output projection, the gated MLP product and the MLP down projection) were stored in an 8-bit block format (bfloat8_b) instead of bf16. (3) The decoder's RMSNorm layers ran at a lower math fidelity (HiFi2). (4) The LM head, which turns the last hidden state into a score for every word, ran at HiFi2 without fp32 accumulation.

The fix sets these four, and the attention of each decode step, to bf16 and HiFi4 with fp32 accumulation in `accurate`; `fast` is unchanged. It applies to the whole package (Python API, server and scripts). On the same test prompts, fed the fp32 output of the layer before, each decoder layer of the fixed code now differs from fp32 about as much as the bf16 CPU reference does. Evidence: [`rootcause/README.md`](packaging/evidence/p150/wavefive-r7-9700x/rootcause/README.md).

### Post-fix measurement (separate, not the verdict)

After the run above, the cause of the misses was found and fixed (see [What caused the misses, and the fix](#what-caused-the-misses-and-the-fix)). The fixed code then went through the same check once more: the same steps, reference manifest, fp32 and bf16 references, factor and floors, scored 2026-12-17 with the code at `bd0f71c` ([`cleanroom-v2/results.2026-12-17-fix.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.2026-12-17-fix.json)). It is a second, separate measurement, so it does not replace the verdict above. Its own result: **FAIL**.

| post-fix profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 8 | 6 | 2 | 0 | 0 | 0 |
| `fast` | 8 | 0 | 8 | 0 | 0 | 0 |

- post-fix `accurate`, heldout, medqa_answer_agreement: device vs fp32 0.99, d_device 0.01 > bound 0.001 (e_ref 0): **FAIL**.
- post-fix `accurate`, gate-1.5, medqa_answer_agreement: device vs fp32 0.99, d_device 0.01 > bound 0.001 (e_ref 0): **FAIL**.
- post-fix `fast`: not changed by the fix. Its outputs are byte-identical to the first run's (the same sha256 of every output file in both results files), so its 8 rows are the same as above.
- The fix was found by studying 12 rows of the `heldout` and `heldout-1.5` splits on which the p150a's answer had differed from fp32 (MedGemma-4B: MedQA rows 75, 323 and 477, VQA-RAD rows 83, 179 and 261; MedGemma 1.5: MedQA rows 49, 282 and 284, VQA-RAD rows 3, 13 and 56). Those two splits are therefore not an independent check of the fix, and the pooled task-accuracy rows below include those 12 rows. The `gate` and `gate-1.5` splits were never used to find it. On the splits that were not used to find the fix (`gate`, `gate-1.5`), post-fix `accurate` passes 3 of 4 rows.
- Each of the two `accurate` rows that still miss differs from fp32 on one MedQA question out of 100. On both rows the bf16 CPU reference agrees with fp32 on every question, so `e_ref` is 0 and the bound is the floor alone. On both questions fp32's two best answers are nearly tied.

### Speed cost of the fix

The fix makes `accurate` slower. p50 on the p150a, before (the earlier `accurate` settings, measured 2026-12-11) -> after (the fixed code, measured 2026-12-17); the speed table at the top of the README shows the fixed code:

| `accurate`, p50 | MedGemma-4B | MedGemma-1.5-4B |
| --- | --- | --- |
| Decode, one token, traced | 29.8 -> 32.2 ms (+8.2%) | 29.6 -> 32.1 ms (+8.4%) |
| Prefill, 295-token image prompt | 85.5 -> 89.1 ms (+4.2%) | 84.1 -> 88.5 ms (+5.3%) |
| Served `POST /predict`, chest X-ray, 8 new tokens | 650.7 -> 670.0 ms (+3.0%) | 645.9 -> 666.5 ms (+3.2%) |

Sources: [`speed/p150_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/p150_accurate.jsonl), [`accurate-fix-2026-12-17/speed/p150_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/p150_accurate.jsonl), [`speed/medgemma-1.5-4b-it/p150_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/medgemma-1.5-4b-it/p150_accurate.jsonl), [`accurate-fix-2026-12-17/speed/medgemma-1.5-4b-it/p150_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/medgemma-1.5-4b-it/p150_accurate.jsonl). `fast` was not changed by the fix. All rows: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

### Task accuracy (context only)

**Task accuracy vs ground truth (context, not the v2 verdict). The clean-room v2 verdict (cleanroom-v2/results.json) is unchanged; no task result is a gate.** Accuracy check v2 measures agreement with the same model in fp32 on a CPU, not clinical accuracy. This table counts how often each arm's answer is right against the dataset's own answers: fp32 and bf16 on the CPU, and the p150a. The method was registered in the [task-accuracy addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_2_TASK_ADDENDUM.md) before any task score was computed. A cell gives the p150a's accuracy in %, then D = p150a minus fp32 in percentage points with its paired-bootstrap 95% CI, then the label. The label rule, as the results file records it: `task parity iff CI of device-fp32 within [-T, +T], T = max(1.5*|bf16-fp32|, 0.02)`.

| model | metric | N | fp32 % | bf16 % | `accurate`, first run | `accurate`, post-fix | `fast` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MedGemma-4B | MedQA | 200 | 56.5 | 56.0 | 54.5, -2.0 [-4.5, 0.0], not shown | 56.5, 0.0 [-1.5, +1.5], parity | 53.5, -3.0 [-6.5, 0.0], not shown |
| MedGemma-4B | VQA-RAD closed | 102 | 60.8 | 62.7 | 58.8, -2.0 [-7.8, +2.9], not shown | 61.8, +1.0 [-3.9, +5.9], not shown | 62.7, +2.0 [-4.9, +8.8], not shown |
| MedGemma-4B | VQA-RAD open, exact match | 98 | 22.4 | 23.5 | 21.4, -1.0 [-4.1, +2.0], not shown | 22.4, 0.0 [0.0, 0.0], parity | 24.5, +2.0 [-3.1, +7.1], not shown |
| MedGemma-4B | VQA-RAD open, token F1 | 98 | 33.2 | 34.3 | 30.5, -2.7 [-6.9, +1.0], not shown | 33.2, -0.0 [-0.1, 0.0], parity | 35.1, +1.8 [-2.7, +6.9], not shown |
| MedGemma-1.5-4B | MedQA | 200 | 52.5 | 53.0 | 50.5, -2.0 [-6.0, +2.0], not shown | 52.0, -0.5 [-1.5, 0.0], parity | 51.0, -1.5 [-6.0, +3.0], not shown |
| MedGemma-1.5-4B | VQA-RAD closed | 102 | 45.1 | 48.0 | 42.2, -2.9 [-9.8, +3.9], not shown | 49.0, +3.9 [0.0, +8.8], not shown | 42.2, -2.9 [-8.8, +2.9], not shown |
| MedGemma-1.5-4B | VQA-RAD open, exact match | 98 | 14.3 | 15.3 | 11.2, -3.1 [-8.2, +1.0], not shown | 14.3, 0.0 [0.0, 0.0], parity | 11.2, -3.1 [-7.1, 0.0], not shown |
| MedGemma-1.5-4B | VQA-RAD open, token F1 | 98 | 28.1 | 31.1 | 25.1, -3.0 [-6.9, +0.7], not shown | 29.5, +1.4 [-0.6, +4.0], parity | 23.2, -5.0 [-9.0, -1.3], not shown |

- First run: parity in 0 of 16 primary rows (`accurate` 0 of 8). Post-fix `accurate`: parity in 6 of 8. `fast` did not change: its outputs are byte-identical, so its rows are the same in both reports. Evidence: [`task-accuracy/results.json`](packaging/evidence/p150/wavefive-r7-9700x/task-accuracy/results.json), [`task-accuracy/post-fix-2026-12-17/results.json`](packaging/evidence/p150/wavefive-r7-9700x/task-accuracy/post-fix-2026-12-17/results.json).
- With 98 to 200 questions per row the confidence intervals span several percentage points, so "not shown" does not by itself mean the p150a is worse.
- Before the post-fix outputs were scored, the sha256 of every output file was committed in the [dated note](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_2_NOTE_2026-12-17.md). Scores of the fixed code against the dataset answers already existed then, from separate device test runs, so the note shows only that the files were fixed before this scoring read them.

## Limitations

- Research use only. Do not use its outputs as a MedGemma accuracy benchmark.
- Batch 1 on one chip, one request at a time. At most one image per request; prompt plus generated tokens at most 4096. Greedy decoding only: no sampling, no streaming, no tool calling.
- The weights are gated: accept the Health AI Developer Foundations terms on Hugging Face before the first run.
- On the pinned tt-metal a p150a does not open with Ethernet dispatch; set `TT_DISPATCH_CORE_TYPE=worker`. The first start on a chip converts the weights into the tt weight cache before it serves.
- MedGemma-1.5-4B runs on 2D images only; its 3D CT input is out of scope.
- Prompts longer than 512 tokens have little device evidence. No prompt padded to 1024 or 4096 rows ran on the device.

## Citation

Cite the MedGemma Technical Report as its authors give it: [arXiv:2507.05201](https://arxiv.org/abs/2507.05201).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it) at commit
  `290cda5eeccbee130f987c4ad74a59ae6f196408`, or with `MEDGEMMA_MODEL=medgemma-1.5-4b-it`
  [google/medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it) at commit
  `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b`, from Hugging Face. Their chat templates are not in this repository
  either.
- **Upstream terms.** Both checkpoints are gated and governed by the
  [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms),
  including its use restrictions. Your use of the weights, and of anything you serve with them, is governed by
  those terms.
- **Download.** Accept the terms on each model page with your own Hugging Face account, then log in and download
  the pinned commit:

  ```bash
  # hf comes with the Quickstart install (activate that environment first)
  hf auth login          # your own Hugging Face token, from the account that accepted the terms
  hf download google/medgemma-4b-it --revision 290cda5eeccbee130f987c4ad74a59ae6f196408
  hf download google/medgemma-1.5-4b-it --revision 91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b   # optional
  ```

- **Code licence.** The code in this repository and the tt-metal patches in `patches/` are Apache-2.0
  ([LICENSE](LICENSE)); third-party attributions are in [NOTICE](NOTICE).
- **Data.** The two sample images are public and CC0: VQA-RAD test row 0 and a Wikimedia Commons chest X-ray.
  MedQA states no licence, so no MedQA text is shipped. See [NOTICE](NOTICE) and
  `code/tt_medgemma/samples/README.md`.
