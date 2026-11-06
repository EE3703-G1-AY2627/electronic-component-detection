#!/bin/bash
# Submits the training job. Usage: bash run.sh [GPU type], for example: bash run.sh a100-80
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
GPU_TYPE="${1:-a100-40}"

# Check these now, instead of finding out after waiting in the queue.
for file in .venv/bin/activate YOLO_Project.ipynb dataset.zip; do
    if [[ ! -f "$file" ]]; then
        echo "Missing $file. Run setup_env.sh first and check the folder structure." >&2
        exit 1
    fi
done

JOB_ID=$(sbatch --parsable --gpus="$GPU_TYPE" job.slurm)
echo "Submitted job $JOB_ID on $GPU_TYPE"
echo "Check its status: squeue -u $USER"
echo "Watch its log:    tail -f $PWD/yolo_$JOB_ID.log"
