"""The VM's transformers (5.12.1 in tt-metal's python_env) must encode prompts exactly as the Mac golden's (5.20.2),
or `eval.py --backend tt` in the VM scores a different input than cpu_fp32 did. Host only, no device.

  HF_HUB_CACHE=$DATA/weights HF_HUB_OFFLINE=1 python code/scripts/check_vm_encoding.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import torch  # noqa: E402
import transformers  # noqa: E402

from make_goldens import samples  # noqa: E402
from tt_medgemma.host.preprocess import encode  # noqa: E402
from tt_medgemma.reference.model import load_processor  # noqa: E402
from tt_medgemma.tt import compare  # noqa: E402
from tt_medgemma.weights import SPECS  # noqa: E402

processor = load_processor(SPECS["medgemma-4b-it"])
bad = []
for name, messages in samples().items():
    batch = encode(processor, messages)
    for key, stage in (("input_ids", "input.input_ids"), ("token_type_ids", "input.token_type_ids"), ("pixel_values", "input.pixel_values")):
        if stage not in compare.stages(name):
            continue
        got, ref = batch[key], compare.golden(name, stage)
        same = got.shape == ref.shape and torch.equal(got.to(ref.dtype), ref)
        diff = float((got.float() - ref.float()).abs().max()) if got.shape == ref.shape else float("nan")
        print(f"{name} {key} shape {tuple(got.shape)} equal={same} max_abs={diff}")
        bad += [] if same else [f"{name}:{key}"]
print("transformers", transformers.__version__, "MISMATCH" if bad else "all equal", bad)
sys.exit(1 if bad else 0)
