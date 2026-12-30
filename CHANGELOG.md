# Changelog

All notable changes to medgemma-4b-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2] - 2026-12-31

### Fixed

- The `eval` extra pins `pyarrow<26`. Checked on 2026-12-31 in two clean venvs: `uv pip install --python <venv python> -e '.[eval]'`
  without the pin got pyarrow 27.0.0 with numpy 1.26.4, and `import pyarrow` failed with `ImportError: pyarrow requires NumPy 2.0 or
  newer, found 1.26.4`; with the pin it got pyarrow 25.0.1, and a parquet file was written and read back. The container
  image does not install this extra.
- `docs/ACCURACY.md`: the reproduce commands now fetch the two test splits first.
- `SERVING.md`: it did not say that the simulator chest X-ray smoke test FAILED its first-token check.
- The model card's quickstart downloaded its sample image from a Hugging Face repository that is not public. It now uses
  the file of this tag on GitHub.
- `packaging/evidence/p150/wavefive-r7-9700x/rootcause/README.md`: three statements did not match its `jsonl` records
  (the per-layer error range, the vision feature errors, one last-row error: 0.29, not 0.27). No record or verdict
  changed.

### Changed

- `__version__` is 0.2.2, equal to the release tag. It is the only file under `code/` that this commit changes; the
  entries below also changed `code/PYTHON.md`.
- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs only, after an install test that followed these pages: `SERVING.md` sends a `curl` request instead of running `smoke_test.py` (that needs reference files this release does not ship), uses `venv` and `pip` for the CPU steps and drops `setsid`; the host tests need the `eval` extra; the example output in `PYTHON.md` is what a p150a printed on 2026-12-26.
- Docs only: the README and `PYTHON.md` give install steps a clean machine can follow, on a p150a (inside tt-metal's `python_env`, with worker dispatch) and on a CPU (install `torch` yourself). `SERVING.md` and the Python examples set `TT_DISPATCH_CORE_TYPE=worker` for a p150a, which does not open with the default. No code line, number or result changed. `code/PYTHON.md` changed too, so `code_sha256` in `build_info.json` changed.

## [0.2.1] - 2026-12-25

### Changed

- The docs, the model card and two docstrings now call the measuring machine "the test PC", earlier CHANGELOG entries
  included. Wording only: no number, path or verdict changed.

### Fixed

- The packaged server (`tt-model serve`) could not open a p150a: `serve.env` in `tt-model.yaml` did not set
  `TT_DISPATCH_CORE_TYPE`, the code default is Ethernet dispatch, and the boot failed with `No core coordinate found
  at location: (0, 12, ETH, LOGICAL)`. `serve.env` now sets `worker`.
- The manual uvicorn start in the README already set it and was not affected.
- No model, kernel, accuracy or speed change.

## [0.2.0] - 2026-12-18

### Added

- `code/scripts/rootcause_cpu.py`, `code/scripts/rootcause_device.py` and `code/scripts/rootcause_table.py`: the
  development scripts of the root-cause run of the `accurate` profile (the fp32 reference tokens teacher-forced through
  the CPU references and through the device, with every decoder layer read back). The package does not use them at
  run time.
- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.
- The post-fix measurement of the fixed `accurate` profile, a separate run of the same check that does not replace the
  verdict: `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.2026-12-17-fix.json`.
- Task accuracy against the dataset answers, first run and post-fix, as context next to the verdict:
  `packaging/evidence/p150/wavefive-r7-9700x/task-accuracy/`.
- The root-cause record of the `accurate` profile's drift from fp32:
  `packaging/evidence/p150/wavefive-r7-9700x/rootcause/`.
- Speed of the fixed `accurate` profile: `packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/`
  and its decode trace.

### Changed

- `accurate` profile: decoder activations in bf16 (tt_transformers wrote the prefill Q, the attention output
  projection, the gated MLP product and the down projection in bfloat8_b), the MLP GELU in its tanh form (GELU_TANH)
  instead of the fast-approximate lookup table, and decoder RMSNorm and the LM head at HiFi4 with fp32 accumulation:
  the four settings where the device's drift from fp32 entered (`packaging/evidence/p150/wavefive-r7-9700x/rootcause/`).
  Decode SDPA also runs at HiFi4 with fp32 accumulation. Traced decode on the p150a goes from 29.8 to 32.2 ms per
  token (`docs/PERFORMANCE.md`). `fast` is unchanged.
- The container package pins `torch==2.11.0` (the CPU wheel, tt-metal `18b718f8`'s own pin), and its verify step
  checks it.
- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- The README speed table and the model card read the `accurate` columns from the 2026-12-17 measurement of the fixed
  profile (`packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-17/speed/`); `fast` still reads the
  2026-12-11 run.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub on 2026-12-18
  (`gr00t-h-p150`, `cosmos-h-dreams-p150`, `nnunet-resenc-p150`, `rad-dino-p150`, `midnight-p150` and
  `totalsegmentator-p150`) and no unpublished one (the earlier list had 404 links).

## [0.1.2] - 2026-12-17

### Removed

- Not listed in the 0.1.1 entry: 0.1.1 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read.

### Fixed

- NOTICE names the vendored tt-med-common (`code/tt_medgemma/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.1.1] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC's
  evidence, the baseline for the 15% regression check.

### Changed

- Development tooling, not used by the package at run time: the accuracy check v2 reference and gate runner
  (`code/scripts/cleanroom_v2.py`), with tt-med-common 0.2.0 vendored. Its results are not in this release.

### Fixed

- The tt-metal overlay applies its patches in Python when `git` and `patch` are missing.
- The Hugging Face package ships `tt_py_test_utils_common`, which the `models/common` shims import.
- The ETH-dispatch marker comment in `tt/runtime.py` is in this repository's own words.

## [0.1.0] - 2026-12-15

### Added

- First public release of MedGemma 4B on Tenstorrent p150a.
- TTNN port of `google/medgemma-4b-it` for one Tenstorrent p150a, pinned to tt-metal v0.81.0-rc1 (`18b718f8`), with the `tt` and `cpu_fp32` backends and the `fast` and `accurate` profiles.
- MedGemma-1.5-4B (`google/medgemma-1.5-4b-it`) through `MEDGEMMA_MODEL=medgemma-1.5-4b-it`.
- Python API (`tt_medgemma.MedGemma`) and a FastAPI server with `POST /predict` and a non-streaming `POST /v1/chat/completions` subset.
- Device speed evidence from one p150a in the test PC, measured on 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/`.
- README in the public layout, `docs/VALIDATION.md` (accuracy validation in progress; results in v0.2), `docs/PERFORMANCE.md`, `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow for ruff and the host tests.
