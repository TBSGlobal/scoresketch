#!/usr/bin/env bash
# Create a virtualenv with everything ScoreSketch's server needs.
#   ./setup.sh          -> melody + piano modes (Basic Pitch)
#   ./setup.sh --song   -> also full-song mode (Demucs + PyTorch, ~1-2 GB)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3.11}
command -v ffmpeg >/dev/null || { echo "Please install ffmpeg first (apt install ffmpeg / brew install ffmpeg)"; exit 1; }
[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -r server/requirements.txt
pip install --no-deps basic-pitch==0.4.0
if [ "${1:-}" = "--song" ]; then
  pip install -r server/requirements-song.txt --extra-index-url https://download.pytorch.org/whl/cpu
  python -c "from demucs.pretrained import get_model; get_model('htdemucs')"  # download weights once
fi
echo "Done. Start with:  . .venv/bin/activate && uvicorn server.app:app --port 8000"
