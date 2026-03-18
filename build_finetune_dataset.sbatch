#!/bin/bash

#SBATCH --job-name=finetune
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=03:00:00
#SBATCH --partition=common
#SBATCH --gres=gpu:1
#SBATCH --qos=jk438520_common

set -euo pipefail

source .venv/bin/activate

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

srun python3 build_finetune_dataset.py