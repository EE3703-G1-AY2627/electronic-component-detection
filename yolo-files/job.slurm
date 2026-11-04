#!/bin/bash
#SBATCH --job-name=yolo
#SBATCH --partition=gpu-long
#SBATCH --gpus=a100-40
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=yolo_%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
mkdir -p out

# Run every cell. The outputs are saved to out/YOLO_Project.ipynb as each cell finishes.
papermill YOLO_Project.ipynb out/YOLO_Project.ipynb -k python3 --log-output --no-progress-bar
