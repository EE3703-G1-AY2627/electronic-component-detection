#!/bin/bash
# Creates the virtual environment and installs requirements.txt on a GPU node.
# Usage, from the login node: bash setup_env.sh [GPU type], for example: bash setup_env.sh a100-80
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
GPU_TYPE="${1:-a100-40}"

# The login node has no GPU, so rerun this script on a GPU node.
if [[ -z "$SLURM_JOB_ID" ]]; then
    exec srun --gpus="$GPU_TYPE" --cpus-per-task=4 --mem=16G --time=01:00:00 bash setup_env.sh "$GPU_TYPE"
fi

# 1. Create the virtual environment (only the first time)
# pip is installed separately, because not every system's Python can add it to a venv.
if [[ ! -f .venv/bin/pip ]]; then
    python3 -m venv --without-pip .venv
    curl -sSf https://bootstrap.pypa.io/get-pip.py | .venv/bin/python
fi

# 2. Activate it and install the packages
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 3. Stop with an error if PyTorch can't see the GPU
python - <<'EOF'
import torch

assert torch.cuda.is_available(), "PyTorch cannot see a GPU"
print(f"GPU: {torch.cuda.get_device_name(0)} | Pytorch {torch.__version__}")
EOF
