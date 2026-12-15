#!/usr/bin/env bash
# Detached ttsim run from the Mac: packaging/sim_run.sh <out stem> <command...>
# Runs <command> inside the ttsim VM from the repo root under setsid + nohup, writes <stem>.log and <stem>.exit.
# Weights and the tt weight cache come from the local data dir (HF cache layout), offline.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$(cd "$REPO/../../data/medgemma-4b-p150" && pwd)"
STEM="$1"; shift
export PATH="$(cd "$REPO/../../env/sim-arm64/bin" && pwd):$PATH"
CMD="$*"
limactl shell ttsim-arm64 bash -lc "source ~/ttsim-env.sh; cd '$REPO'; \
  export PYTHONPATH='$REPO/code':\$PYTHONPATH TT_LOGGER_LEVEL=\${TT_LOGGER_LEVEL:-Warning} \
         HF_HUB_CACHE='$DATA/weights' HF_HUB_OFFLINE=1 TT_MEDGEMMA_DATA='$DATA' MEDGEMMA_TT_CACHE='$DATA/tt_cache'; \
  setsid nohup bash -c '$CMD > $STEM.log 2>&1; echo \$? > $STEM.exit' < /dev/null > /dev/null 2>&1 & echo started $STEM"
