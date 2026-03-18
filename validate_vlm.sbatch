#!/bin/bash

#SBATCH --job-name=validate
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=01:00:00
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --qos=jk438520_a100

set -euo pipefail

source .venv/bin/activate

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs eval/runs

RUN_DIR="eval/runs/$(date +%Y%m%d_%H%M%S)"

srun python validate_vlm.py \
  --model-id TianheWu/VisualQuality-R1-7B \
  --lora-adapter runs/vqr1-vl-vqa/checkpoint-210 \
  --examples eval/prepared/validation_examples.jsonl \
  --images-root eval/images \
  --output-dir "$RUN_DIR" \
  --bf16 \
  --infer-batch-size 8 \
  --image-min-pixels 262144 \
  --image-max-pixels 786432 \
  --overview-max-side 1536 \
  --max-tiles 2 \
  --max-new-tokens 50

printf "Validation output: %s\n" "$RUN_DIR"
