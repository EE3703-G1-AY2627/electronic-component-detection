#!/bin/bash
#SBATCH --job-name=ultralytics
#SBATCH --partition=gpu-long
#SBATCH --gpus=a100-40
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=ultralytics_%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
mkdir -p out

# Run every cell. The outputs are saved to out/Ultralytics_Comparison.ipynb as each cell finishes.
papermill Ultralytics_Comparison.ipynb out/Ultralytics_Comparison.ipynb -k python3 --log-output --no-progress-bar
