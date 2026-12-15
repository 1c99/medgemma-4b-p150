"""Does the server path encode a shipped sample request exactly as the goldens' prompt? Host only, no device.

Reads `<sample>.request.json`, sends its image through the same steps the server takes (file bytes -> base64 ->
bytes -> api.load_image -> api.build_messages -> preprocess.encode), and compares input_ids, token_type_ids,
attention_mask and pixel_values with the sample's goldens (count of differing pixels and the largest difference).
  python code/scripts/check_server_encoding.py --sample cxr_describe
"""

import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402, F401
import transformers  # noqa: E402

from tt_medgemma.api import build_messages  # noqa: E402
from tt_medgemma.host.preprocess import encode  # noqa: E402
from tt_medgemma.reference.model import load_processor  # noqa: E402
from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.weights import SPECS  # noqa: E402

SAMPLES = ROOT / "code" / "tt_medgemma" / "samples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="cxr_describe", help="the golden sample to compare with")
    ap.add_argument("--request", type=Path, help="request.json to encode (default: the shipped <sample>.request.json)")
    a = ap.parse_args()
    req_path = a.request or SAMPLES / f"{a.sample}.request.json"
    req = json.loads(req_path.read_text())
    image = (base64.b64decode(base64.b64encode((req_path.parent / req["image_file"]).read_bytes()))
             if req.get("image_file") else None)
    batch = encode(load_processor(SPECS["medgemma-4b-it"]), build_messages(req["prompt"], image, req.get("system")))
    out = {"sample": a.sample, "request": str(req_path), "transformers": transformers.__version__}
    for key in ("input_ids", "token_type_ids", "attention_mask", "pixel_values"):
        stage = f"input.{key}"
        if stage not in compare.stages(a.sample):
            continue
        got, ref = batch[key].float(), compare.golden(a.sample, stage).float()
        same_shape = got.shape == ref.shape
        diff = (got - ref).abs() if same_shape else None
        out[key] = {"shape": list(got.shape), "golden_shape": list(ref.shape), "equal": same_shape and bool((diff == 0).all()),
                    "n_diff": int((diff > 0).sum()) if same_shape else None,
                    "n_diff_over_half_level": int((diff > 1 / 255).sum()) if same_shape else None, "numel": got.numel(),
                    "max_abs": float(diff.max()) if same_shape else None}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
