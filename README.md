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
| Vision tower and projector, one image (p50, N=10) | 270.1 | 271.9 | ms |
| Prefill, 295-token image prompt (p50, N=10) | 66.2 | 85.5 | ms |
| Decode, one token, traced (p50, N=96) | 20.0 | 29.8 | ms |
| Time to first token, Python `model(...)`, image prompt (p50, N=10) | 355.5 | 375.7 | ms |
| Served `POST /predict`, chest X-ray, 8 new tokens, client wall (p50, N=10) | 561.7 | 650.7 | ms |
| MedGemma-1.5-4B decode, one token, traced (p50, N=96) | 19.9 | 29.6 | ms |

Source: [`speed/medgemma-1.5-4b-it/p150_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/medgemma-1.5-4b-it/p150_accurate.jsonl), [`speed/medgemma-1.5-4b-it/p150_fast.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/medgemma-1.5-4b-it/p150_fast.jsonl), [`speed/p150_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/p150_accurate.jsonl), [`speed/p150_fast.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/p150_fast.jsonl) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/medgemma-4b-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a**.

Every speed row with its N, p90 and evidence file: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/medgemma-4b-p150
cd medgemma-4b-p150
pip install -e ".[server]"
hf auth login    # an account that accepted the google/medgemma-4b-it terms
```

**Run.**

```python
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

## Validation

**Accuracy validation in progress: the p150a outputs are being compared against fp32 reference outputs, using pass criteria fixed before measurement. Results will be published in v0.2.**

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
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token, from the account that accepted the terms
  hf download google/medgemma-4b-it --revision 290cda5eeccbee130f987c4ad74a59ae6f196408
  hf download google/medgemma-1.5-4b-it --revision 91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b   # optional
  ```

- **Code licence.** The code in this repository and the tt-metal patches in `patches/` are Apache-2.0
  ([LICENSE](LICENSE)); third-party attributions are in [NOTICE](NOTICE).
- **Data.** The two sample images are public and CC0: VQA-RAD test row 0 and a Wikimedia Commons chest X-ray.
  MedQA states no licence, so no MedQA text is shipped. See [NOTICE](NOTICE) and
  `code/tt_medgemma/samples/README.md`.
