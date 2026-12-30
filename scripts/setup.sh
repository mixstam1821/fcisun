#!/usr/bin/env bash
# One-time setup: virtual environment, packages, and the published model (into live/).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_URL="${MODEL_URL:-https://github.com/mixstam1821/fcisun/releases/download/model-v1/fcisun-model.zip}"

python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is needed"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
if [ "$(uname)" = Linux ]; then       # CPU build: much smaller than the default CUDA one
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install "fcicube[all] @ git+https://github.com/mixstam1821/fcicube"
pip install -e ".[test]"

if [ -f live/work/runs/main/calibration.json ]; then
  echo "live/ already has a model: not downloading another one."
else
  echo "Downloading the model..."
  python - "$MODEL_URL" <<'PY'
import io, sys, urllib.error, urllib.request, zipfile
try:
    data = urllib.request.urlopen(sys.argv[1]).read()
except urllib.error.URLError as e:
    print(f"No published model found ({e}).\nThe demo and your own training work without it (docs/GUIDE.md).")
else:
    zipfile.ZipFile(io.BytesIO(data)).extractall("live")
    print("The model is in live/. Next: scripts/run_live.sh")
PY
fi
echo "Setup done. For the fcisun command: source .venv/bin/activate"
