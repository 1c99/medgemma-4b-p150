"""Frozen gate for check_tt.py (declared before the run).

`pcc` maps (variant, rows, ref) -> PCC, where rows is image|text and ref is hf_image (HF with token_type_ids) or
hf_causal (HF without, i.e. what unpatched tt-metal implements). Pure python so the host suite can test it.
"""

IMAGE_BAR = 0.999  # committed fast chain, layer 0, image rows: 0.999377
TEXT_BAR = 0.9995  # same run, text rows: 0.999956


def verdict(pcc: dict, as_patched: str = "patched") -> dict:
    p, u = as_patched, "unpatched"
    checks = {
        "patched image rows track HF with the image mask": pcc[(p, "image", "hf_image")] > pcc[(p, "image", "hf_causal")],
        "unpatched image rows track HF without it": pcc[(u, "image", "hf_causal")] > pcc[(u, "image", "hf_image")],
        f"patched image rows PCC >= {IMAGE_BAR}": pcc[(p, "image", "hf_image")] >= IMAGE_BAR,
        f"patched text rows PCC >= {TEXT_BAR}": pcc[(p, "text", "hf_image")] >= TEXT_BAR,
    }
    return {"variant": p, "pass": all(checks.values()), "checks": checks}
