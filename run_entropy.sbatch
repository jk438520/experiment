#!/bin/bash

#SBATCH --job-name=finetune
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=01:00:00
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --qos=jk438520_a100

set -euo pipefail

source .venv/bin/activate

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

srun python3 prepare_dataset.py