#!/usr/bin/env bash
# Creates gui/.venv and installs requirements.txt. Usage: bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# 1. Create the virtual environment (only the first time) and activate it. Windows venvs use Scripts/, others bin/.
if [[ ! -d .venv ]]; then
    "$(command -v python || command -v python3)" -m venv .venv
fi
if [[ -f .venv/Scripts/activate ]]; then source .venv/Scripts/activate; else source .venv/bin/activate; fi

# 2. Install the packages. PyPI's Windows build of PyTorch is CPU-only, so NVIDIA machines fetch the CUDA build first.
python -m pip install --upgrade pip
if command -v nvidia-smi >/dev/null; then
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi
python -m pip install -r requirements.txt

# 3. Report the device the GUI will run on
python -c "import torch; print('Ready, running on', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
