import argparse
import json
import os
import re
from typing import List

from build_finetune_dataset import convert_dataset


def replace_camera_names(text: str) -> str:
    text = re.sub(r"\bmonalisa\b", "Image A", text, flags=re.IGNORECASE)
    text = re.sub(r"\bmotorola\b", "Image B", text, flags=re.IGNORECASE)
    return text


def discover_examples(images_dir: str, comparisons_dir: str) -> List[dict]:
    examples: List[dict] = []
    comp_files = sorted([x for x in os.listdir(comparisons_dir) if x.isdigit()])
    image_names = sorted(os.listdir(images_dir))

    for ex_id in comp_files:
        expected_path = os.path.join(comparisons_dir, ex_id)
        with open(expected_path, "r", encoding="utf-8") as f:
            expected_raw = f.read().strip()

        mona = [x for x in image_names if x.startswith(f"{ex_id}_") and "_monalisa_" in x]
        moto = [x for x in image_names if x.startswith(f"{ex_id}_") and "_motorola_" in x]

        if len(mona) != 1 or len(moto) != 1:
            continue

        examples.append(
            {
                "id": ex_id,
                "image_a": mona[0],
                "image_b": moto[0],
                "camera_a": "Image A",
                "camera_b": "Image B",
                "source_camera_a": "Monalisa",
                "source_camera_b": "Motorola",
                "expected_raw": expected_raw,
                "expected": replace_camera_names(expected_raw),
            }
        )

    return examples


def write_jsonl(rows: List[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-time preparation of validation examples.")
    parser.add_argument("--images-dir", default="eval/images")
    parser.add_argument("--comparisons-dir", default="eval/comparisons")
    parser.add_argument("--output", default="eval/prepared/validation_examples.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    examples = discover_examples(args.images_dir, args.comparisons_dir)
    examples = sorted(examples, key=lambda x: x["id"])
    
    raw_output = args.output.replace(".jsonl", "_raw.jsonl")
    if raw_output == args.output:
        raw_output += ".raw"
        
    write_jsonl(examples, raw_output)

    print(f"Discovered {len(examples)} raw validation examples, building unified dataset...")
    output_dir = os.path.dirname(args.output) or "."
    convert_dataset(
        input_path=raw_output,
        output_path=args.output,
        images_root=args.images_dir,
        tiles_dir=os.path.join(output_dir, "tiles"),
        overviews_dir=os.path.join(output_dir, "overviews"),
        overview_max_side=1536,
        max_tiles=2,
        tile_ratio=0.35,
        stride_ratio=0.2,
        iou_threshold=0.35,
    )

    print(f"Saved unified validation dataset to {args.output}")

if __name__ == "__main__":
    main()
