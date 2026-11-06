#!/usr/bin/env bash
# Launches the GUI. Usage: bash scripts/run.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ ! -d .venv ]]; then
    echo "No virtual environment found. Run scripts/setup.sh first." >&2
    exit 1
fi
if [[ -f .venv/Scripts/activate ]]; then source .venv/Scripts/activate; else source .venv/bin/activate; fi
python main.py
