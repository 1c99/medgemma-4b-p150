"""A request whose image is the golden prompt's pixels: the golden `input.pixel_values` (896 x 896, normalized with
mean 0.5 and std 0.5) mapped back to 8-bit RGB and saved as PNG, next to a copy of the sample's request.json that
points at it. The processor's resize of an 896 x 896 image is the identity, so the server encodes exactly the golden
pixels; check it with check_server_encoding.py --request in the same environment as the server. Host only.

  python code/scripts/make_golden_pixels_request.py --sample cxr_describe --out-dir eval/sim/image_path/golden_pixels
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from tt_medgemma.tt import compare  # noqa: E402

SAMPLES = ROOT / "code" / "tt_medgemma" / "samples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="cxr_describe")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "eval" / "sim" / "image_path" / "golden_pixels")
    a = ap.parse_args()
    p = compare.golden(a.sample, "input.pixel_values")
    u8 = torch.round((p.float() * 0.5 + 0.5) * 255).clamp(0, 255).to(torch.uint8)
    back = (u8.float() / 255 - 0.5) / 0.5
    assert torch.equal(back.to(p.dtype), p), "golden pixel_values are not an exact 8-bit image"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    png = a.out_dir / f"{a.sample}.golden_pixels.png"
    Image.fromarray(u8[0].permute(1, 2, 0).numpy(), "RGB").save(png)
    req = json.loads((SAMPLES / f"{a.sample}.request.json").read_text()) | {"image_file": png.name}
    (a.out_dir / f"{a.sample}.request.json").write_text(json.dumps(req) + "\n")
    print(f"wrote {png} and {a.out_dir / f'{a.sample}.request.json'}")


if __name__ == "__main__":
    main()
