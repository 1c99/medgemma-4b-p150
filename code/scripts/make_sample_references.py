"""Write code/tt_medgemma/samples/<stem>.reference.json: the fp32 CPU reference's /predict body for each shipped
<stem>.request.json, through the Python API (cpu_fp32 backend), timing removed. The server smoke test and the e2e
device test compare against these files.

    PYTHONPATH=code python code/scripts/make_sample_references.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tt_medgemma import MedGemma  # noqa: E402

SAMPLES = ROOT / "code" / "tt_medgemma" / "samples"


def main():
    with MedGemma.from_pretrained(backend="cpu_fp32", warmup=False) as model:
        for req in sorted(SAMPLES.glob("*.request.json")):
            spec = json.loads(req.read_text())
            image = SAMPLES / spec["image_file"] if spec.get("image_file") else None
            body = model(spec["prompt"], image=image, system=spec.get("system"),
                         max_new_tokens=spec.get("max_new_tokens")).to_dict()
            body.pop("timing_ms")
            out = SAMPLES / req.name.replace(".request.json", ".reference.json")
            out.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")
            print(out.name, body["token_ids"], repr(body["text"]))


if __name__ == "__main__":
    main()
