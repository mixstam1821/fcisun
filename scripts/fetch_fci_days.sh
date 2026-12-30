#!/usr/bin/env bash
# Download the daytime FCI scans of a list of days into the cube.
#   scripts/fetch_fci_days.sh days.txt data/greece.zarr [first_hour] [last_hour] [parallel] [workers]
# Hours are UTC. 3-17 covers Greece in summer; for Germany use 3-19. It is safe to stop and run it again.
set -uo pipefail
DAYS=${1:?days.txt}; CUBE=${2:?cube.zarr}; H0=${3:-3}; H1=${4:-17}; PAR=${5:-6}; WRK=${6:-8}
while read -r d; do
  [ -z "$d" ] && continue
  echo "=== $d  $(date +%H:%M)"
  fcicube ingest -s "$CUBE" --start "$(printf '%sT%02d:00Z' "$d" "$H0")" --end "$(printf '%sT%02d:50Z' "$d" "$H1")" \
    --parallel "$PAR" --workers "$WRK" </dev/null || echo "WARNING: some scans of $d failed; run the script again later"
done < "$DAYS"
echo "done $(date)"
