"""Render media/ from the shipped image sample through the Python API: the image with its question and the model's
answer, and a JSON record of the call. Records the backend, the profile and whether the ttsim simulator ran it in
media/ATTRIBUTION.md.

    python code/scripts/make_demo.py --backend cpu_fp32     # any machine with the gated weights
    python code/scripts/make_demo.py --backend tt --profile fast   # a p150 (or ttsim: several simulator hours)
"""

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

SAMPLES = ROOT / "code" / "tt_medgemma" / "samples"
MEDIA = ROOT / "media"


def render(image_path: Path, question: str, answer: str, caption: str):
    from PIL import Image, ImageDraw

    img = Image.open(image_path).convert("RGB")
    img.thumbnail((512, 512))
    lines = textwrap.wrap(f"Q: {question}", 70) + textwrap.wrap(f"A: {answer}", 70) + [""] + textwrap.wrap(caption, 80)
    canvas = Image.new("RGB", (max(img.width, 560), img.height + 16 * len(lines) + 20), "white")
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((8, img.height + 10 + 16 * i), line, fill="black")
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", default="fast", choices=["fast", "accurate"])
    a = ap.parse_args()
    from tt_medgemma import MedGemma

    spec = json.loads((SAMPLES / "vqa_rad_test_0000.request.json").read_text())
    image = SAMPLES / spec["image_file"]
    with MedGemma.from_pretrained(backend=a.backend, profile=a.profile, warmup=False) as model:
        out = model(spec["prompt"], image=image, system=spec.get("system"), max_new_tokens=spec["max_new_tokens"])
    sim = bool(os.environ.get("TT_METAL_SIMULATOR"))
    where = "fp32 CPU reference backend" if a.backend == "cpu_fp32" else f"tt backend, {a.profile} profile" + (", ttsim simulator" if sim else "")
    stem = f"demo_{a.backend if a.backend == 'cpu_fp32' else 'tt_' + a.profile}"
    MEDIA.mkdir(exist_ok=True)
    png = MEDIA / f"{stem}.png"
    gold = json.loads((SAMPLES / "samples.json").read_text())[spec["image_file"]]["answer"]
    render(image, spec["prompt"].split("\n")[0], out.text,
           f"medgemma-4b-p150, {where}. VQA-RAD test row 0 (CC0-1.0); the dataset's answer is '{gold}'.").save(png)
    body = out.to_dict()
    body["timing_ms"] = {k: "..." for k in body["timing_ms"]}
    (MEDIA / f"{stem}.json").write_text(json.dumps(body, indent=1) + "\n")
    row = (f"| `{png.name}`, `{stem}.json` | `code/tt_medgemma/samples/vqa_rad_test_0000.png` (VQA-RAD test row 0, "
           f"`flaviagiammarino/vqa-rad`) | CC0-1.0 | downscaled to fit 512 px, question and answer text added | "
           f"{png.stat().st_size // 1024} KB | {a.backend}, {a.profile}, simulator: {'ttsim' if sim else 'none'} |")
    att = MEDIA / "ATTRIBUTION.md"
    lines = [x for x in att.read_text().splitlines() if not x.startswith(f"| `{png.name}`")] if att.is_file() else [
        "# Media attribution", "", "Every file in `media/`, with its source, licence and how it was made.", "",
        "| file | source | licence | changes | size | backend, profile, simulator |", "| --- | --- | --- | --- | --- | --- |"]
    att.write_text("\n".join(lines + [row]) + "\n")
    print(png, repr(out.text))


if __name__ == "__main__":
    main()
