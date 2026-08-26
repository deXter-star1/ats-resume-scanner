#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "Creating virtualenv..."
  python3 -m venv .venv
fi
source .venv/bin/activate

echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "Running API smoke test..."
python tests/smoke_api.py

echo ""
echo "Starting server -> http://127.0.0.1:8000/docs"
uvicorn app.api.main:app --reload --port 8000
