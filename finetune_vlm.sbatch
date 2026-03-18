#!/bin/bash

#SBATCH --job-name=finetune
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=08:00:00
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --qos=jk438520_a100

set -euo pipefail

source .venv/bin/activate

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun python3 finetune_vlm.py \
	--report-to wandb \
	--bf16 \
	--use-lora \
	--lora-r 16 \
	--lora-alpha 32 \
	--lora-dropout 0.05 \
	--gradient-checkpointing \
	--image-max-pixels 786432 \
	--image-min-pixels 262144 \
	--max-length 32768