# Python API: MedGemma-4B-it on Blackhole

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


Use this API from Python code (a pipeline, a notebook, an evaluation script). You do not need the HTTP server: the
server calls this API, so `POST /predict` returns exactly what `model(...).to_dict()` returns, plus the server's own
timings.

Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.

## Install

This package does not declare `ttnn` or `torch`. On a p150a both come from tt-metal's `python_env`; without a card you
install `torch` yourself. Follow one of the two blocks below from the top.

### On a p150a (`tt` backend)

You need Linux with the p150a's driver, firmware and hugepages already set up (`tt-smi` shows the card; see
"Prerequisites" in [tt-metal's INSTALLING.md](https://github.com/tenstorrent/tt-metal/blob/18b718f8cc9c9f15ecec754e28489d1dc915dd81/INSTALLING.md)).
The port was measured on Ubuntu 24.04.5.

Once, build tt-metal at the pinned commit (tt-metal's own source install):

```bash
git clone https://github.com/tenstorrent/tt-metal.git ~/tt-metal
cd ~/tt-metal
git checkout 18b718f8cc9c9f15ecec754e28489d1dc915dd81     # v0.81.0-rc1
git submodule update --init --recursive
sudo ./install_dependencies.sh
./build_metal.sh
./create_venv.sh
```

In every new shell:

```bash
export TT_METAL_HOME=$HOME/tt-metal PYTHONPATH=$HOME/tt-metal
export TT_DISPATCH_CORE_TYPE=worker     # a p150a does not open with the default, Ethernet dispatch
source $TT_METAL_HOME/python_env/bin/activate
```

Then install this package into that environment. It has `uv` but no `pip`:

```bash
git clone https://github.com/1c99/medgemma-4b-p150 ~/medgemma-4b-p150
cd ~/medgemma-4b-p150
uv pip install -e ".[server]"           # ".[server,test]" adds the test tools
hf auth login                           # an account that accepted the google/medgemma-4b-it terms
python examples/quickstart.py           # the shipped sample on the p150a
```

### On any machine (`cpu_fp32` backend, no card)

You need Python 3.10, 3.11 or 3.12 (the package needs `numpy<2`) and about 17 GB of free memory for the fp32 weights.
Install `torch` first, at the version tt-metal `18b718f8` uses. `torchvision` gives the same image preprocessing as on
the card; without it `transformers` falls back to its PIL image processor and the pixel values differ slightly.

```bash
git clone https://github.com/1c99/medgemma-4b-p150
cd medgemma-4b-p150
python3 -m venv .venv && . .venv/bin/activate          # Ubuntu: sudo apt-get install python3-venv first
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[server]"
hf auth login                                          # an account that accepted the google/medgemma-4b-it terms
python examples/quickstart.py --backend cpu_fp32
```

The pip project is the repository's top-level `pyproject.toml`; it installs the package from `code/tt_medgemma`.

| You want to run | Extras |
|---|---|
| the Python API | none |
| the HTTP server (`tt_medgemma.server.app`, see `SERVING.md`) | `server` |
| host tests (no device; device tests skip): `PYTHONPATH=code python -m pytest -q code/tt_medgemma/tests -m "not device"` | `server,test,eval` |
| device tests: `python -m pytest -q code/tt_medgemma/tests/test_pcc_device.py code/tt_medgemma/tests/test_e2e_device.py` | `server,test` |

With `torchvision` installed, `test_host.py::test_pixels_match_documented_contract` fails (the resize differs by one
8-bit level).

The `cpu_fp32` backend (the fp32 CPU reference) needs no `ttnn`; it does need `torch` (above). Its fp32 weights take
17 GB of memory (4.3B parameters x 4 bytes).

## Quickstart

```python
import os
os.environ.setdefault("TT_DISPATCH_CORE_TYPE", "worker")   # a p150a does not open with the default Ethernet dispatch
from tt_medgemma import MedGemma

with MedGemma.from_pretrained(device_id=0) as model:     # weights -> HF cache, device open, warm-up
    out = model("is there evidence of an aortic aneurysm?\nAnswer with a single word or short phrase.",
                image="code/tt_medgemma/samples/vqa_rad_test_0000.png",   # VQA-RAD test row 0, CC0-1.0
                system="You are an expert radiologist.", max_new_tokens=8)
print(out.to_dict())
```

`examples/quickstart.py` runs this snippet on the shipped sample and writes `examples/output/quickstart.json`;
`--backend cpu_fp32` runs it on the fp32 CPU reference instead of the device.

## `MedGemma.from_pretrained(...)`

```python
MedGemma.from_pretrained(
    model_id=None,      # HF repo of the weights; default google/medgemma-4b-it ($HF_MODEL in the server)
    *,
    revision=None,      # default: the pinned commit 290cda5eeccbee130f987c4ad74a59ae6f196408
    profile=None,       # "fast" | "accurate"; default $MEDGEMMA_PROFILE, then "fast"
    backend=None,       # "tt" | "cpu_fp32"; default $MEDGEMMA_BACKEND, then "tt"
    device_id=None,     # default $TT_DEVICE_ID, then 0; one chip per process (pick it with TT_METAL_VISIBLE_DEVICES)
    weights_dir=None,   # a local snapshot of the weights; default $MEDGEMMA_WEIGHTS_DIR, then the HF snapshot
    warmup=None,        # default: one short text prompt, two tokens, so decode is compiled and its trace captured ($MEDGEMMA_WARMUP=none skips it)
) -> MedGemma
```

What it does, in order: resolves the weights (`weights_dir`, then `$MEDGEMMA_WEIGHTS_DIR`, then
`huggingface_hub.snapshot_download` of the pinned revision, restricted to the weights, config, tokenizer and
chat-template files), loads the processor of that snapshot, then builds the backend.

- `tt`: applies the two tt-metal patches of this package in-process (`tt_medgemma.tt.overlay`: copies of the nine
  patched tt-metal files, each checked against the blob its patch was made from), opens the chip (mesh 1x1, ETH
  dispatch by default, which does not open a p150a on the unpatched pinned tt-metal: set
  `TT_DISPATCH_CORE_TYPE=worker`; `auto` also works), and builds tt-metal's Gemma 3 model arguments with the profile's precision from
  `tt_medgemma/tt/profiles.py`. The converted device weights are cached under
  `$TT_MEDGEMMA_DATA/tt_cache/<profile>-<weights fingerprint>` (default `~/.cache/tt_medgemma`; `$MEDGEMMA_TT_CACHE`
  moves it). The fingerprint covers config.json and the sha256 of each safetensors shard, so other weights never
  load this cache; the first start on new weights hashes them once (about 8.6 GB). A failure raises; there is no CPU fallback.
- `cpu_fp32`: HF `Gemma3ForConditionalGeneration` in float32 with eager attention and deterministic algorithms.

`MedGemma.DEFAULT_REPO`, `DEFAULT_REVISION`, `MODEL_NAME`, `ENV_PREFIX` and `DEFAULT_PROFILE` hold the defaults.

## Warm-up

With the default warm-up, `from_pretrained` runs one short text prompt for one token before it returns, so the first
call does not pay for the device kernel compile of the text path. An image prompt also runs the vision tower; its
kernels compile on the first image call.

## Call: `model(prompt, image=None, *, system=None, messages=None, max_new_tokens=None)`

- `prompt`: the user's text. `image`: a path, bytes, a PIL image or an HxWx3 uint8 array; at most one per call,
  resized to 896 x 896 by the processor. `system`: an optional system prompt.
- `messages`: instead of `prompt`/`image`/`system`, a chat in the processor's format: roles `system`, `user`,
  `assistant`; content a string or a list of `{"type": "text", "text": ...}` and `{"type": "image", "image": ...}`
  parts; the last message must be the user's.
- `max_new_tokens`: 1 to 1024 (default 64); prompt plus generated tokens at most 4096.

Decoding is greedy and stops at the end-of-sequence or end-of-turn token of the pinned chat template. Bad inputs raise
`tt_medgemma.api.InputError` (a `ValueError`; the server answers 400).

On the `tt` backend a call runs one prefill of the prompt, which fills each layer's KV cache, and then one decode
forward per further token at the next position. On hardware that decode forward is a replayed ttnn trace, captured once
(at warm-up) and recaptured after a compile; `MEDGEMMA_DECODE_TRACE=0` decodes untraced, with the same logits.
`MEDGEMMA_DECODE=reprefill` re-runs the full prefill for every token instead (a debug fallback).

## Output

`MedGemmaOutput`: `text` (decoded, special tokens removed), `token_ids` (generated ids, the stop token included),
`finish_reason` (`stop` or `length`), `prompt_tokens`, `backend`, `profile` and `timing_ms` (`preprocess`, `generate`,
`postprocess`, `model_total`, milliseconds). `to_dict()` is the `/predict` body:

```json
{"model": "medgemma-4b-p150", "weights": "google/medgemma-4b-it@290cda5eeccbee130f987c4ad74a59ae6f196408",
 "backend": "tt", "profile": "fast", "text": "No.", "token_ids": [3771, 236761, 107, 106], "finish_reason": "stop",
 "usage": {"prompt_tokens": 295, "completion_tokens": 4, "total_tokens": 299},
 "timing_ms": {"preprocess": "...", "generate": "...", "postprocess": "...", "model_total": "..."}}
```

## Lifetime and information

- `model.close()` closes the chip; idempotent. `with` calls it for you; an unclosed `tt` model is closed when Python
  exits.
- `model.info`: backend, profile, the precision row of the profile, weights (repo, revision), warm-up time, limits
  and the stop token ids. `model.device_info`: backend, arch, mesh shape, the dispatch mode and compute grid
  the chip opened with, and whether the ttsim simulator is in use.
- One model per process per chip. Calls are not thread-safe; the server serializes them with a lock.

## Tests

From the repository root, with `code/` on `PYTHONPATH` (or the package installed):

- Host, no device: `python -m pytest -q code/tt_medgemma/tests -m "not device"`. `test_api_host.py` runs the
  `cpu_fp32` backend on the shipped samples and needs the gated weights (it skips without access);
  `test_server_host.py` runs the app with a stub model. Tests that read local goldens skip unless
  `$TT_MEDGEMMA_DATA/goldens` holds them (`code/scripts/make_goldens.py`).
- Device (one p150 or the ttsim simulator): `python -m pytest -q code/tt_medgemma/tests/test_pcc_device.py
  code/tt_medgemma/tests/test_e2e_device.py`. The e2e test runs `from_pretrained(backend="tt")` on the shipped samples
  and `code/scripts/eval.py` on rows of the VQA-RAD and MedQA splits (data from `code/scripts/fetch_samples.py`), each
  against the fp32 CPU reference on the same inputs.
- The v1 frozen gates are not part of the public release; accuracy check v2 results are in `docs/ACCURACY.md`.

## Limits

- Batch 1, one chip, one image per call, 4096 tokens of prompt plus output, greedy decoding only.
- Device outputs differ slightly from the fp32 CPU reference: an answer whose two most likely tokens are close can
  change (the model card's Limitations section has the measured numbers).
- Speed was measured on one p150a (the test PC, `docs/PERFORMANCE.md`); accuracy check v2 results are in `docs/ACCURACY.md`.
- Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
