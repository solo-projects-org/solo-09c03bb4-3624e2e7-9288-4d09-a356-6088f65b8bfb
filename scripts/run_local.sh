#!/usr/bin/env bash
# Run the CTR training API locally with the project dependencies installed.
#
#   python3 -m venv .venv
#   . .venv/bin/activate
#   pip install -r requirements-torch-cpu.txt
#   pip install -r requirements.txt
#   ./scripts/run_local.sh
#
# Override the port with CTR_PORT=8010 ./scripts/run_local.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export CTR_HOST="${CTR_HOST:-0.0.0.0}"
export CTR_PORT="${CTR_PORT:-8000}"
exec python3 -m uvicorn app.main:app --host "$CTR_HOST" --port "$CTR_PORT" --workers 1
