# Samples

> **Release v0.2.** The `*.reference.json` files described here are not in this release. Accuracy check v2
> results are in `docs/ACCURACY.md`.


| file | source | licence | sha256 |
|---|---|---|---|
| `vqa_rad_test_0000.png` | VQA-RAD test row 0, `flaviagiammarino/vqa-rad@bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9` (Lau et al., 2018) | CC0-1.0 (dataset card) | `d56f4ac9dc43ed55d308a8fcff3a45513900e0f7648bbc86a7ff4d1270f9705f` |
| `chest_xray_pa_3-8-2010.png` | [Wikimedia Commons, Chest_Xray_PA_3-8-2010.png](https://commons.wikimedia.org/wiki/File:Chest_Xray_PA_3-8-2010.png), by Stillwaterising | CC0 (Commons API `extmetadata.LicenseShortName`) | `a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1` |
| `samples.json` | the two images' source, licence, sha256, and the VQA-RAD question and answer | as above | |
| `vqa_rad_test_0000.request.json` | the request of the VQA-RAD sample: its VQA-RAD test row 0 question, system prompt, image file, `max_new_tokens` | the question CC0-1.0 (VQA-RAD dataset card); the instruction suffix and other fields Apache-2.0 | |
| `text_question.request.json` | the request of the text sample: prompt, system prompt, `max_new_tokens`; the question was written for this package | Apache-2.0 | |
| `cxr_describe.request.json` | the request of the chest X-ray sample ("Describe this X-ray", 8 new tokens), the golden `cxr_describe` prompt; the KV-decode server run uses it | Apache-2.0 | |
| `text_long.request.json` | a text request whose fp32 greedy answer runs past 8 tokens ("List the four chambers of the human heart.", 8 new tokens), for the multi-token KV-decode server run; written for this package | Apache-2.0 | |
| `vqa_rad_test_0000.reference.json`, `text_question.reference.json`, `text_long.reference.json`, `cxr_describe.reference.json` | the `/predict` body of the `cpu_fp32` backend (the fp32 CPU reference) for each request, timings removed (`code/scripts/make_sample_references.py`); the smoke test and the e2e device test compare against these | outputs of `google/medgemma-4b-it` | |
| `*.medgemma-4b-it.reference.json` | the fp32 CPU golden capture of the same prompts: greedy token ids and the top-5 last-token logits (`code/scripts/make_goldens.py`) | outputs of `google/medgemma-4b-it` | |
| `*.medgemma-1.5-4b-it.reference.json` | the fp32 CPU golden capture of the same prompts for MedGemma-1.5-4B: greedy token ids and the top-5 last-token logits (`code/scripts/make_goldens.py` with `MEDGEMMA_MODEL=medgemma-1.5-4b-it`) | outputs of `google/medgemma-1.5-4b-it` (HAI-DEF terms) | |
| `*.standin-tiny.reference.json` | outputs of the random-weight stand-in `hf-internal-testing/tiny-random-Gemma3ForConditionalGeneration@a4faf7f7`, for tests that run without the gated weights; not MedGemma outputs | generated | |

Eval data that is not redistributed here: the VQA-RAD and MedQA test splits (`code/scripts/fetch_samples.sh`).
MedQA (`openlifescienceai/medqa@153e61cdd129eb79d3c27f82cdf3bc5e018c11b0`) states no licence, so no MedQA text is in
this package.

Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
