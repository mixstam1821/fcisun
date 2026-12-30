#!/usr/bin/env bash
# Download new scans, forecast, show the live map. Ctrl-C stops everything.
#   PORT=9799 scripts/run_live.sh
set -euo pipefail
cd "$(dirname "$0")/../live"
[ -f ../.venv/bin/activate ] || { echo "Run scripts/setup.sh first."; exit 1; }
source ../.venv/bin/activate
PORT="${PORT:-8080}"

[ -f work/runs/main/calibration.json ] && [ -f work/background.npz ] || {
  echo "No model in live/work. Run scripts/setup.sh, or use your own: fcisun pack model, then unzip it into live/."; exit 1; }

[ -f ~/.eumetsat_keys ] && source ~/.eumetsat_keys
if [ -z "${EUMETSAT_CONSUMER_KEY:-}" ] || [ -z "${EUMETSAT_CONSUMER_SECRET:-}" ]; then
  echo "Free EUMETSAT keys needed: https://api.eumetsat.int/api-key/"
  read -rp "Consumer key: " EUMETSAT_CONSUMER_KEY
  read -rsp "Consumer secret: " EUMETSAT_CONSUMER_SECRET; echo
  (umask 077; printf 'export EUMETSAT_CONSUMER_KEY=%q\nexport EUMETSAT_CONSUMER_SECRET=%q\n' \
     "$EUMETSAT_CONSUMER_KEY" "$EUMETSAT_CONSUMER_SECRET" > ~/.eumetsat_keys)
fi
export EUMETSAT_CONSUMER_KEY EUMETSAT_CONSUMER_SECRET

# one copy at a time, so taking over a leftover cube lock is safe
if command -v flock >/dev/null; then
  exec 9>.run.lock
  flock -n 9 || { echo "Already running."; exit 1; }
fi

[ -d data/live.zarr ] || fcicube init -s data/live.zarr --bbox=19,34,30,42 \
  --start "$(python -c 'from datetime import *; print((datetime.now(timezone.utc)-timedelta(days=1)).strftime("%Y-%m-%dT00:00Z"))')" \
  --channels wv_63,ir_87,ir_105,ir_123,vis_06,nir_16

echo "Getting the last 90 minutes of scans (a few minutes)..."
fcicube ingest -s data/live.zarr --start now-90m || echo "Some scans failed; continuing."
fcisun live -c experiment.toml --once        # first forecast, creates the map page

trap 'kill 0' EXIT
fcicube watch -s data/live.zarr --backfill-hours 2 --force-lock &
fcisun serve -c experiment.toml --port "$PORT" &
echo "Map: http://localhost:$PORT/index.html   (forecasts only in daylight)"
fcisun live -c experiment.toml
