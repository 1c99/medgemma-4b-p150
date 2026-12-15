#!/usr/bin/env bash
# Download the public eval data this package does not redistribute, sha256-checked, into the data-dir layout that
# code/scripts/eval.py and tests/test_e2e_device.py read: ${MEDGEMMA_SAMPLES:-${TT_MEDGEMMA_DATA:-$HOME/.cache/tt_medgemma}}.
#   vqa-rad/data/...  VQA-RAD test split, flaviagiammarino/vqa-rad@bcf91e76 (CC0-1.0)
#   medqa/data/...    MedQA test split, openlifescienceai/medqa@153e61cd (no licence stated: local evaluation only,
#                     never redistributed)
# Nothing downloaded here is executed; the files are read with pandas only.
set -euo pipefail
DEST="${MEDGEMMA_SAMPLES:-${TT_MEDGEMMA_DATA:-$HOME/.cache/tt_medgemma}}"
HF=https://huggingface.co/datasets

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() {  # fetch <url> <sha256> <path under DEST>
  local url="$1" sum="$2" rel="$3"
  mkdir -p "$(dirname "$DEST/$rel")"
  if [ -f "$DEST/$rel" ] && [ "$(sha256 "$DEST/$rel")" = "$sum" ]; then
    echo "ok      $rel"; return
  fi
  curl -fsSL --retry 3 -o "$DEST/$rel.part" "$url"
  [ "$(sha256 "$DEST/$rel.part")" = "$sum" ] || { echo "sha256 mismatch: $rel" >&2; exit 1; }
  mv "$DEST/$rel.part" "$DEST/$rel"; echo "fetched $rel"
}

fetch "$HF/flaviagiammarino/vqa-rad/resolve/bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet" \
  eb520bdab1116dd4f420120da19049d2315389fa126d031f65ec42e153264ea7 vqa-rad/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet
fetch "$HF/openlifescienceai/medqa/resolve/153e61cdd129eb79d3c27f82cdf3bc5e018c11b0/data/test-00000-of-00001.parquet" \
  2e2634bd8320931ecdd6b1a5d3f0e5e2a92730ca37d10dd2336b03ee2e8db9eb medqa/data/test-00000-of-00001.parquet

echo "eval data in $DEST"
