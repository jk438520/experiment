# Validation Pipeline

## Step 1 (one-time): prepare validation data

Run once when validation source files change.

```bash
python prepare_validation_dataset.py \
  --images-dir eval/images \
  --comparisons-dir eval/comparisons \
  --output eval/prepared/validation_examples.jsonl
```

This script:
- Maps camera labels in expected text: `Monalisa` -> `Image A`, `Motorola` -> `Image B`.
- Creates a clean normalized JSONL file used by all validation runs.

Validation/inference image loading now applies EXIF orientation normalization before any saved outputs, overviews, or tiles. This prevents 90-degree flips and keeps A/B crops aligned to the same normalized region.

## Step 2: run inference/validation

```bash
python validate_vlm.py \
  --model-id TianheWu/VisualQuality-R1-7B \
  --examples eval/prepared/validation_examples.jsonl \
  --images-root eval/images \
  --output-dir eval/runs/local_test \
  --bf16
```

With LoRA adapter:

```bash
python validate_vlm.py \
  --model-id TianheWu/VisualQuality-R1-7B \
  --lora-adapter runs/vqr1-vl-vqa/checkpoint-10 \
  --examples eval/prepared/validation_examples.jsonl \
  --images-root eval/images \
  --output-dir eval/runs/lora_test \
  --bf16
```

## Standalone HTML viewer

`validate_vlm.py` writes `index.html` with embedded manifest data (no `fetch` required).
Run any static server, for example:

```bash
python -m http.server 8000
```

Then open:

- `http://localhost:8000/eval/runs/<run_dir>/index.html`

## SLURM

```bash
sbatch validate_vlm.sbatch
```

## Output structure

```text
eval/runs/<run_dir>/
  results.jsonl
  manifest.json
  index.html
  examples/
    <id>/
      original/
        image_a.*
        image_b.*
      processed/
        overview_a.jpg
        overview_b.jpg
        tile_a_0.jpg
        tile_b_0.jpg
        ...
      prompt.txt
      expected.txt
      prediction.txt
```
