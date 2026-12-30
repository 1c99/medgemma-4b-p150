# Serving MedGemma-4B-it on Blackhole with tt-model-manager

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


This repo is the source of the tt-model container package `1c99/medgemma-4b-p150` (`kind: tt-dit-server`, schema
5.1): `tt-model.yaml` is the manifest, `code/` the port, and `code/tt_medgemma/server/app.py` the ASGI app uvicorn
runs. The weights are a pinned pointer to the gated upstream repo, never baked into the image.

Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1), unpatched; patches 0001 and 0002 (`patches/`) are applied in-process by `tt_medgemma.tt.overlay` |
| weights | `google/medgemma-4b-it` @ `290cda5eeccbee130f987c4ad74a59ae6f196408`, gated (Health AI Developer Foundations terms; `hf auth login`); weights, config, tokenizer and chat-template files |
| app | `tt_medgemma.server.app:app` (uvicorn; the lifespan does weights, then device, then warm-up) |
| device recipe | `ttnn.open_mesh_device(mesh_shape=MeshShape(1, 1), l1_small_size=32768, dispatch_core_config=DispatchCoreConfig(ETH))` (`code/tt_medgemma/tt/runtime.py`; `TT_DISPATCH_CORE_TYPE=worker` drops the ETH config) |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |

## 1. Run on the host

### Any machine, `cpu_fp32` backend (no device)

The fp32 CPU reference of the same weights behind the same app. The package's own Mac smoke run used port 20301.

`torch` is not declared by this package, so install it first ([PYTHON.md](PYTHON.md#on-any-machine-cpu_fp32-backend-no-card)).

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e '.[server,test]'
.venv/bin/hf auth login
MEDGEMMA_BACKEND=cpu_fp32 MEDGEMMA_PROFILE=fast PYTHONPATH=code \
  .venv/bin/python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_medgemma.server.app:app &
S=$!; until curl -s http://127.0.0.1:20000/health | grep -q '"ok"'; do kill -0 $S || break; sleep 5; done
curl -s http://127.0.0.1:20000/predict -H 'Content-Type: application/json' -d @code/tt_medgemma/samples/text_question.request.json; echo; kill -TERM $S; wait $S
```

### ttsim simulator, `tt` backend

On a host with tt-metal built at `18b718f8` and the ttsim Blackhole simulator (`TT_METAL_SIMULATOR`,
`TT_METAL_SLOW_DISPATCH_MODE=1`), the same app runs the `tt` backend. The simulator is slow: in this package's
`fast` run, one 34-layer prefill of the 27-token text sample took 37 minutes of wall time on a shared simulator VM
(31 for the same request on `/v1/chat/completions`), and an image prompt adds several hours for the vision tower.
Simulator times are not hardware latency. Run it detached and with the warm-up off.

```bash
export PYTHONPATH=$PWD/code:$TT_METAL_HOME HF_HUB_OFFLINE=1   # weights already in the HF cache
MEDGEMMA_BACKEND=tt MEDGEMMA_PROFILE=fast MEDGEMMA_WARMUP=none \
  nohup python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_medgemma.server.app:app > server.log 2>&1 &
S=$!; until curl -s http://127.0.0.1:20000/health | grep -q '"ok"'; do kill -0 $S || break; sleep 5; done
curl -s http://127.0.0.1:20000/predict -H 'Content-Type: application/json' -d @code/tt_medgemma/samples/text_question.request.json; echo; kill -TERM $S; wait $S
```

Multi-token runs with KV decode (`fast`, port 20301, `packaging/sim_server_smoke.sh fast <sample> 8 <stem>`,
that evidence is not in this release): on the chest X-ray sample (`--sample cxr`, base64 PNG, the device vision
tower inside the backend) the smoke test FAILED its first-token check: the first token differed from the fp32 CPU
reference's (the simulator answered "This is a standard anteroposterior", fp32 "Okay, based on the provided chest
X"). `/predict` and `/v1/chat/completions` answered with the same 8 tokens. `/predict`
took 10.2 hours of simulator wall time for the tower, the prefill and 7 decode forwards. The text sample
`--sample text_long` (`SKIP_CHAT=1`) generated 8 tokens in 1.4 simulator hours in `fast`, and in 2.5 simulator hours
in `accurate` (`packaging/sim_server_smoke.sh accurate text_long 8`), while two other simulator jobs shared the VM.
Token agreement with fp32 CPU greedy is what accuracy check v2 measures; its results are in
`docs/ACCURACY.md`.

### p150

Served on the p150a of the test PC; speed in [docs/PERFORMANCE.md](docs/PERFORMANCE.md). The commands are the ttsim ones without the simulator variables and with the
warm-up on (`MEDGEMMA_WARMUP=text`, the default); the device tests are
`python -m pytest -q code/tt_medgemma/tests/test_pcc_device.py code/tt_medgemma/tests/test_e2e_device.py`.

On a p150a, also `export TT_DISPATCH_CORE_TYPE=worker` (the default, Ethernet dispatch, does not open the card on the
unpatched pinned tt-metal), run inside tt-metal's `python_env`, and install with `uv pip` (that environment has no
`pip`). The setup commands are in [PYTHON.md](PYTHON.md#on-a-p150a-tt-backend).

Boot: weights (snapshot download at the pinned commit), then the patch overlay, the device open and the weight
conversion into the tt weight cache (`$TT_MEDGEMMA_DATA/tt_cache/<profile>-<weights fingerprint>`, default `~/.cache/tt_medgemma`; the fingerprint hashes
config.json and every safetensors shard once per new weights), then
the warm-up prompt; uvicorn logs `Application startup complete` after that. A startup failure raises and uvicorn
exits non-zero; there is no CPU fallback. SIGTERM closes the chip under the model lock.

## 2. Package, serve, push

Run every `tt-model` command from this directory (`source.tt_metal` and `extra_code[].root: code` resolve against
the working directory) and point `--out` outside it.

```bash
# needs tt-model-manager (the tt_kernel module and the tt-model command), which this repository does not install
# offline validation (no Docker, no device): must print VALID
python -c "from tt_kernel.container_manifest import load_container_manifest as L; m=L('tt-model.yaml', check_sources=True); p=m.resolve_profile(); print('VALID', m.name, m.kind, p.hardware, p.mesh_device)"

# build the image: requires amd64 + Docker; not run
tt-model package --container tt-model.yaml --out <build dir>

# serve + smoke + stop, once per serve profile: requires amd64 + Docker + p150; not run
HF_TOKEN=<token of an account that accepted the terms> \
  bash code/scripts/container_smoke.sh <build dir>/medgemma-4b-p150 20000 --profile fast
HF_TOKEN=... bash code/scripts/container_smoke.sh <build dir>/medgemma-4b-p150 20000 --profile accurate

# publish: copy the overlay files onto the staged dir, then push: requires the owner; not run
rsync -a PYTHON.md SERVING.md tt-model.yaml pyproject.toml build_info.json examples media patches <build dir>/medgemma-4b-p150/
HF_TOKEN=... tt-model push <build dir>/medgemma-4b-p150 --publish
```

Before publishing, the owner records the image in `build_info.json`. The published README.md is generated from the `card:` block of
`tt-model.yaml`.

## 3. Request and response contract

### 3.1 `POST /predict` (`application/json`; unknown fields are a 422)

| field | meaning |
|---|---|
| `prompt` | the user's text (required) |
| `image` | optional `{"data": "<base64 PNG or JPEG>", "format": "auto"}`; at most one, 8 bits per channel (16-bit and float images are a 400: window them first), at most `MEDGEMMA_MAX_IMAGE_PIXELS` pixels (default 40000000), resized to 896 x 896 |
| `system` | optional system prompt |
| `max_new_tokens` | optional, 1 to 1024, default 64; prompt plus generated tokens at most 4096 |

### 3.2 `POST /v1/chat/completions` (non-streaming subset)

Accepted fields: `model` (ignored), `messages`, `max_tokens`, `temperature` (0 only). Roles `system`, `user`,
`assistant`; content a string or a list of `{"type": "text"}` and `{"type": "image_url", "image_url": {"url":
"data:image/...;base64,..."}}` parts; at most one image per request. Anything else (`stream`, `n`, `tools`, sampling
parameters, remote image URLs) is a 400. The response is an OpenAI `chat.completion` with `usage` and `timing_ms`.

### 3.3 Response (200)

`/predict` returns `model`, `weights`, `backend`, `profile`, `text`, `token_ids` (the stop token included),
`finish_reason` (`stop` or `length`), `usage` and `timing_ms` (`preprocess`, `generate`, `postprocess`,
`model_total` from the model; `decode`, `lock_wait` (time queued behind other requests for the chip), `model_call`,
`total` from the server; milliseconds). `GET /health`, `/v1/health`, `/info`, `/` and `/v1/models` run on the event
loop, not the worker threads that queue for the chip, so they answer while generations wait. `GET /health` and
`/v1/health` always answer 200 with `status` (`ok`, `starting`, `error`), `backend`, `profile`, `device` and `error`.
`GET /info` adds the precision row of the profile, the weights, the limits and the boot and warm-up times.
`GET /v1/models` lists the weights repo.

### 3.4 Errors

400 for bad input (an image that is not an 8-bit PNG or JPEG or is over the pixel cap, more than one image, an empty
prompt, too many tokens, a chat field outside the subset, chat turns out of order), 413 for a body over
`MEDGEMMA_MAX_BODY_MB` (counted as it arrives, so a chunked upload is cut off too), 422 for a `/predict` schema error, 503 while the model starts or
after a failed start, 500 for an inference failure (with its detail) or a non-finite output.

### 3.5 Environment the app reads (lifespan only, never at import)

| variable | meaning |
|---|---|
| `HF_MODEL` | weights repo id (set by tt-model; default `google/medgemma-4b-it`) |
| `TT_MODEL_WEIGHTS_REVISION`, then `TT_WEIGHTS_REVISION` | weights commit (default: the pinned one) |
| `MEDGEMMA_WEIGHTS_DIR` | a local snapshot instead of the Hub |
| `MEDGEMMA_BACKEND` | `tt` (the image pins it) or `cpu_fp32` |
| `MEDGEMMA_PROFILE` | `fast` or `accurate` (each serve profile pins it; default `fast`) |
| `MEDGEMMA_WARMUP` | `text` (default) or `none` |
| `MEDGEMMA_MAX_BODY_MB` | request body limit, default 32 |
| `MEDGEMMA_MAX_IMAGE_PIXELS` | decoded image size limit (width x height), default 40000000; read once at startup (`/info` reports it) |
| `MEDGEMMA_DECODE` | `kv` (default: one prefill, then KV-cache decode) or `reprefill` (re-run the prefill per token, debug only) |
| `MEDGEMMA_DECODE_TRACE` | `1` (default on hardware: decode replays a captured ttnn trace) or `0` (untraced decode, the same logits); off on ttsim. `/info` `device.decode_trace` reports it |
| `TT_MESH_SHAPE` | must be `1x1` |
| `TT_DEVICE_ID` | must be 0; choose the chip with `TT_METAL_VISIBLE_DEVICES` |
| `TT_DISPATCH_CORE_TYPE` | `eth` (default), `worker` or `auto`. On a p150a with the unpatched pinned tt-metal, `eth` does not open the card: set `worker` (stock Tensix-column dispatch, 11x10 grid). Release v0.2.1 sets it in the packaged server's `serve.env`. `auto` picks `eth` only when the tt-metal tree has the Blackhole ETH-dispatch patch. `/info` `device.dispatch` and `device.grid` report what opened |
| `TT_MEDGEMMA_DATA`, `MEDGEMMA_TT_CACHE` | data dir (patched-module overlay, tt weight cache) and the tt weight cache alone |

## 4. Caveats

- The `tt` backend was served on the p150a of the test PC (`docs/PERFORMANCE.md`); the container image was not
  built and `container_smoke.sh` was not run.
- Generation prefills once (filling each layer's KV cache) and then runs one decode forward per further token
  (tt_transformers' decode path at the pinned tag). KV decode keeps all 34 decoder layers resident on the device,
  because the cache lives in each layer. Decode speed on the p150a is in `docs/PERFORMANCE.md`.
  `MEDGEMMA_DECODE=reprefill` instead re-runs the full prefill for every token, a debug fallback.
- The tt weight cache lives in the container's home directory by default and is rebuilt when the container is
  recreated; set `TT_MEDGEMMA_DATA` to a persistent mount to keep it.
- vLLM serving (`kind: vllm-plugin`) is not built. It would need a registered `TTGemma3ForConditionalGeneration`
  subclass that applies this package's precision profiles, and tt-metal's paged chunked attention has no image-block
  mask, so a chunked image prefill would attend causally.
