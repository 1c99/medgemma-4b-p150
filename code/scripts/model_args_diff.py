"""gemma3 ModelArgs built for MedGemma-4B and MedGemma-1.5-4B on one mesh, attribute by attribute.

tt-metal derives `model_name` from the HF_MODEL path and keys some settings by it (for example the prefill chunk size
by `base_model_name`). Every attribute that is not a tensor, module or callable is compared; the run exits 1 when any
differ apart from the name fields.

    python code/scripts/model_args_diff.py --profile fast --out <jsonl>
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tt_medgemma.tt.profiles import PROFILES  # noqa: E402
from tt_medgemma.tt.runtime import DATA, make_args, open_mesh  # noqa: E402
from tt_medgemma.weights import MODELS  # noqa: E402

NAME_FIELDS = {"model_name", "base_model_name", "CKPT_DIR", "TOKENIZER_PATH", "CACHE_PATH", "weight_cache_path",
               "model_cache_path", "hf_model_name"}


def scalars(obj) -> dict:
    out = {}
    for k, v in vars(obj).items():
        if isinstance(v, (bool, int, float, str, type(None))):
            out[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (bool, int, float, str, type(None))) for x in v):
            out[k] = list(v)
        elif isinstance(v, dict) and all(isinstance(x, (bool, int, float, str, type(None))) for x in v.values()):
            out[k] = {str(a): b for a, b in v.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="fast", choices=sorted(PROFILES))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    profile = PROFILES[a.profile]
    seen = {}
    with open_mesh() as mesh:
        for key, spec in MODELS.items():
            args = make_args(mesh, profile, max_seq_len=4096, weights_dir=DATA / "weights" / spec.hf_cache_dir)
            seen[key] = scalars(args) | {"max_prefill_chunk_size": args.max_prefill_chunk_size}
    (a4, a15) = seen.values()
    diff = {k: [a4.get(k), a15.get(k)] for k in sorted(set(a4) | set(a15)) if a4.get(k) != a15.get(k)}
    unexpected = sorted(k for k in diff if k not in NAME_FIELDS and "path" not in k.lower())
    rec = {"profile": a.profile, "compared": len(set(a4) | set(a15)), "differ": diff, "unexpected": unexpected,
           "models": list(seen)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps(rec, default=str), flush=True)
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
