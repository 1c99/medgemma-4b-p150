#!/usr/bin/env bash
# On a p150 host, from the repo root: serve the tt backend with uvicorn, time the served row of the speed table, stop
# the server. Usage: packaging/p150_served_speed.sh <profile> <out.jsonl> [iters]   (PORT overrides 20301)
# The server is started from this shell, never from a process that opened the device.
{
set -u
PROFILE="$1"; OUT="$2"; ITERS="${3:-10}"; PORT="${PORT:-20301}"
python packaging/port_free.py "$PORT" \
  || { echo "port $PORT is in use"; exit 98; }
MEDGEMMA_BACKEND=tt MEDGEMMA_PROFILE="$PROFILE" MEDGEMMA_WARMUP=text TT_MESH_SHAPE=1x1 \
  python -m uvicorn --host 127.0.0.1 --port "$PORT" --lifespan on tt_medgemma.server.app:app > "${OUT%.jsonl}_${PROFILE}_server.log" 2>&1 &
S=$!
R=1
for _ in $(seq 1800); do
  if curl -sf "http://127.0.0.1:$PORT/health" | grep -q '"status": *"ok"'; then
    python code/scripts/speed_table.py --part served --profile "$PROFILE" --iters "$ITERS" --url "http://127.0.0.1:$PORT" --out "$OUT"
    R=$?; break
  fi
  kill -0 "$S" 2>/dev/null || { echo "server exited"; break; }
  sleep 2
done
kill -TERM "$S"; wait "$S"; echo "server exit $?"
exit "$R"
}
