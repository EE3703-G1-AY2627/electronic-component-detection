#!/bin/bash
# Creates the virtual environment, installs requirements.txt and downloads the COCO-pretrained weights on a GPU node.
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

# Ultralytics installs opencv-python, which needs display libraries that a GPU node may not have.
# The headless build provides the same cv2 module without them, as in the from-scratch environment.
pip uninstall -y opencv-python
pip install --force-reinstall --no-deps opencv-python-headless

# 3. Stop with an error if PyTorch can't see the GPU, then download the weights.
# Doing this now means a download problem shows up here, not after waiting in the queue.
mkdir -p weights
python - <<'EOF'
import cv2
import torch
import ultralytics
from ultralytics import YOLO

assert torch.cuda.is_available(), "PyTorch cannot see a GPU"
print(f"GPU: {torch.cuda.get_device_name(0)} | Pytorch {torch.__version__} | Ultralytics {ultralytics.__version__} | OpenCV {cv2.__version__}")

for name in ("yolov8s", "yolo11s"):
    YOLO(f"weights/{name}.pt")
    print(f"Downloaded weights/{name}.pt")
EOF
