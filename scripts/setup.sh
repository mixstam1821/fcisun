#!/usr/bin/env bash
# One-time setup: virtual environment and packages. With MODEL_URL set, also the trained model (into live/).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is needed"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
[ "$(uname)" = Linux ] && pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU build
pip install "fcicube[all] @ git+https://github.com/mixstam1821/fcicube"
pip install -e ".[test]"
if [ -n "${MODEL_URL:-}" ]; then
  mkdir -p live
  python - "$MODEL_URL" <<'PY'
import io, sys, urllib.request, zipfile
zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(sys.argv[1]).read())).extractall("live")
PY
  [ -f live/experiment.toml ] || cp examples/live.toml live/experiment.toml
fi
echo "Ready. Next: source .venv/bin/activate && fcisun demo demo --days 14 --epochs 2 --base 8"
