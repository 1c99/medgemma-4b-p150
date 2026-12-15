"""Download pinned eval data into the data dir and copy redistributable sample images into samples/."""

import hashlib
import io
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tt_medgemma.tt.runtime import DATA  # noqa: E402

DATASETS = {
    "vqa-rad": ("flaviagiammarino/vqa-rad", "bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9"),
    "medqa": ("openlifescienceai/medqa", "153e61cdd129eb79d3c27f82cdf3bc5e018c11b0"),
}
VQA_RAD_TEST = "vqa-rad/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet"
VQA_SAMPLE_ROWS = (0,)
CXR_URL = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import pandas as pd
    from PIL import Image

    hf = ROOT / ".venv" / "bin" / "hf"
    for name, (repo, rev) in DATASETS.items():
        if not (DATA / name / "README.md").exists():
            subprocess.run([str(hf), "download", repo, "--repo-type", "dataset", "--revision", rev, "--local-dir", str(DATA / name)], check=True)

    samples = ROOT / "code" / "tt_medgemma" / "samples"
    samples.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA / VQA_RAD_TEST)
    manifest = {}
    for i in VQA_SAMPLE_ROWS:
        out = samples / f"vqa_rad_test_{i:04d}.png"
        Image.open(io.BytesIO(df.iloc[i]["image"]["bytes"])).convert("RGB").save(out)
        manifest[out.name] = {"source": f"{DATASETS['vqa-rad'][0]}@{DATASETS['vqa-rad'][1]} test row {i}", "license": "CC0-1.0",
                              "question": df.iloc[i]["question"], "answer": df.iloc[i]["answer"], "sha256": sha256(out)}
    cxr = samples / "chest_xray_pa_3-8-2010.png"
    if not cxr.exists():
        req = urllib.request.Request(CXR_URL, headers={"User-Agent": "tt-medgemma-port/0.1 (research)"})
        cxr.write_bytes(urllib.request.urlopen(req).read())
    manifest[cxr.name] = {"source": CXR_URL, "license": "CC0 (Stillwaterising, via Wikimedia Commons)", "sha256": sha256(cxr)}
    (samples / "samples.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
