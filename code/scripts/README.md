# code/scripts

Every script runs the `MEDGEMMA_MODEL` checkpoint (`medgemma-4b-it` by default, or `medgemma-1.5-4b-it`): weights, goldens, gate files and fp32 references follow it (`tt_medgemma/weights.py`).

| script | purpose | device |
|---|---|---|
| `fetch_samples.sh` | downloads the VQA-RAD and MedQA test splits (sha256-checked) into the data-dir layout `eval.py` reads; nothing is redistributed | no |
| `fetch_samples.py` | the same data plus the shipped sample images, through `hf download` | no |
| `eval.py` | task metrics on the frozen gate / held-out splits: VQA-RAD closed accuracy and open token F1, MedQA letter accuracy; backends `cpu_fp32`, `cpu_bf16`, `tt` | `tt` only |
| `compare_results.py` | paired deltas between two `eval.py` result files | no |
| `bench.py` | stage breakdown of warm API calls (preprocess, generate, postprocess, end to end; p50 / p99); `--host-only` times the host stages without loading the model; on ttsim the output is labelled `simulator` | yes (`--host-only`: no) |
| `profile_ops.py` | device-operation counts per vision block and decoder layer (`--mode sim`, no times) or the tt-metal profiler run on a p150 (`--mode hw-run`) | yes |
| `profile_summary.py` | markdown op tables from a `profile_ops.py` sim JSON or a profiler ops CSV | no |
| `make_goldens.py` | per-stage fp32 CPU goldens (tensors to `$TT_MEDGEMMA_DATA/goldens`, manifest to `tests/goldens`) | no |
| `model_args_diff.py` | builds gemma3 `ModelArgs` for both MedGemma checkpoints on one mesh and lists every attribute that differs; exit 1 unless only names and paths differ | yes |
| `make_sample_references.py` | `samples/<sample>.reference.json` from the `cpu_fp32` backend of the API | no |
| `make_demo.py` | renders `media/` from the shipped image sample through the API and records it in `media/ATTRIBUTION.md` | `tt` only |
| `container_smoke.sh` | serves one serve profile of the built package, runs `server/smoke_test.py` against it, keeps the evidence, always stops it | yes |
| `freeze_e2e_gates.py` | freezes or checks `tests/test_e2e_device.gates.json` from recorded simulator runs | no |
| `run_vision_stages.py`, `run_decoder_stages.py` | per-stage PCC of the device vision tower and text decoder against the fp32 goldens | yes |
| `run_device_tests.py` | the device tests (`-m device`) with a JUnit report | yes |
| `check_patch_0002.py`, `diag_vision_block.py`, `mask_fix_logits.py`, `cpu_bf16_vision_drift.py`, `check_vm_encoding.py` | numerics checks of the two tt-metal patches, the vision tower and the host encoding | some |
| `throughput_probe.py` | CPU speed probe with random 4B weights | no |

Everything here ships in `code/` on the Hub and inside the image (`source.extra_code` lists `scripts`).
