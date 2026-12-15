#!/usr/bin/env bash
# Inside the ttsim VM (via packaging/sim_run.sh): serve the tt backend with uvicorn, run the smoke test once, stop the
# server with SIGTERM. Usage: packaging/sim_server_smoke.sh <profile> <sample> <max_new_tokens> <out stem>
# SMOKE_ARGS adds smoke_test.py arguments (e.g. --request <file> --reference <file>); PORT overrides the port.
# Port 20791, not 20000: Lima forwards guest ports to the Mac's localhost, where the other ports' smoke tests use 20000.
# The body is one brace group ending in exit, so bash parses it whole before running: an edit to this file while a
# run is in flight cannot change that run (the Oct 27 cxr run read the edited file from its old offset and started a
# second smoke client).
{
set -u
PROFILE="$1"; SAMPLE="$2"; N="$3"; STEM="$4"; PORT="${PORT:-20791}"
export PYTHONPATH="$PWD/.vm-site:$PYTHONPATH" TT_LOGGER_LEVEL=error
# A server already on PORT would answer this smoke test in place of the one started here.
python packaging/port_free.py "$PORT" \
  || { echo "port $PORT is in use: refusing to run the smoke test against another server"; exit 98; }
MEDGEMMA_BACKEND=tt MEDGEMMA_PROFILE="$PROFILE" MEDGEMMA_WARMUP=none TT_MESH_SHAPE=1x1 \
  python -m uvicorn --host 127.0.0.1 --port "$PORT" --lifespan on tt_medgemma.server.app:app > "$STEM.server.log" 2>&1 &
S=$!
python code/tt_medgemma/server/smoke_test.py --url "http://127.0.0.1:$PORT" --wait 21600 --expect-backend tt \
  --profile "$PROFILE" --sample "$SAMPLE" --max-new-tokens "$N" ${SKIP_CHAT:+--skip-chat} ${SMOKE_ARGS:-} --out "$STEM.smoke.json" &
C=$!
# A server that dies (a failed start on a p150) would leave the client polling /health for --wait seconds.
while kill -0 "$C" 2>/dev/null && kill -0 "$S" 2>/dev/null; do sleep 1; done
if ! kill -0 "$S" 2>/dev/null && kill -0 "$C" 2>/dev/null; then
  echo "server exited before the smoke test finished"; kill -TERM "$C"; wait "$C"; wait "$S"; echo "server exit $?"; exit 97
fi
wait "$C"; R=$?
kill -TERM "$S"; wait "$S"; echo "server exit $?"
echo "smoke exit $R"
exit "$R"
}
