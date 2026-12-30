#!/usr/bin/env bash
# Download new scans, forecast, show the map. Ctrl-C stops everything.
#   PORT=9800 scripts/run_live.sh [folder with experiment.toml and work/]     (default: live)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
cd "${1:-$ROOT/live}"
PORT="${PORT:-8080}"
[ -f ~/.eumetsat_keys ] && source ~/.eumetsat_keys
: "${EUMETSAT_CONSUMER_KEY:?set EUMETSAT_CONSUMER_KEY and EUMETSAT_CONSUMER_SECRET (https://api.eumetsat.int/api-key/)}"
: "${EUMETSAT_CONSUMER_SECRET:?set EUMETSAT_CONSUMER_SECRET}"
[ -f work/runs/main/calibration.json ] || { echo "no trained model in $PWD/work/runs/main"; exit 1; }
if [ ! -d data/live.zarr ]; then
  fcicube init -s data/live.zarr --bbox=19,34,30,42 --start "$(date -u -d yesterday +%Y-%m-%dT00:00Z)" \
    --channels wv_63,ir_87,ir_105,ir_123,vis_06,nir_16
fi
echo "getting the last 90 minutes of scans..."
fcicube ingest -s data/live.zarr --start now-90m || echo "some scans failed; going on"
trap 'kill $(jobs -p) 2>/dev/null' EXIT
fcicube watch -s data/live.zarr --backfill-hours 2 &
fcisun serve -c experiment.toml --port "$PORT" &
fcisun live -c experiment.toml
