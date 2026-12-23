#!/bin/zsh
# Double-click to start the thesis demo (prepared for this Mac only).
# Python: $DEMO_PYTHON if set, else the thesis environment in ~/ecg-thesis/.venv, else python3.
cd "$(dirname "$0")"
PY="${DEMO_PYTHON:-$HOME/ecg-thesis/.venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
echo "Demo Tugas Akhir - memakai Python: $PY"
exec "$PY" server.py
