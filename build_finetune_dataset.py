import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image, ImageOps, ImageStat


BASE_PROMPT = (
    "You are a visual quality assessment tool. You are given two images of the same "
    "scene taken with 2 different cameras. Compare them in high detail and output only "
    "short comparative lines. Do not mention camera brands or model names, only use "
    "'Image A' and 'Image B'. For each pair or view provided below, the first image "
    "always represents Image A, and the second image always represents Image B."
)

EXAMPLE_BLOCK = """Example style:
darker shadows and midtones on Image B (narrower tonal range)
higher and uneven noise on Image B
visible colorful spots on both
darker and less details in shadows on Image A
uneven structure on Image B (it's not a real structure, it's just noise pretending to be one), on Image A denoised surface
colder white balance and smaller saturation on Image A"""


@dataclass(frozen=True)
class NormBox:
    x: float
    y: float
    w: float
    h: float


def load_jsonl(path: str) -> List[dict]:
    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_rgb_exif_corrected(path: str) -> Image.Image:
    # Apply EXIF orientation before any resizing/cropping so both images share a correct frame.
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def normalized_to_pixel_box(box: NormBox, width: int, height: int) -> Tuple[int, int, int, int]:
    x0 = int(box.x * width)
    y0 = int(box.y * height)
    x1 = int((box.x + box.w) * width)
    y1 = int((box.y + box.h) * height)
    x0 = max(0, min(x0, width - 1))
    y0 = max(0, min(y0, height - 1))
    x1 = max(x0 + 1, min(x1, width))
    y1 = max(y0 + 1, min(y1, height))
    return (x0, y0, x1, y1)


def iou(a: NormBox, b: NormBox) -> float:
    ax1, ay1 = a.x + a.w, a.y + a.h
    bx1, by1 = b.x + b.w, b.y + b.h

    inter_x0 = max(a.x, b.x)
    inter_y0 = max(a.y, b.y)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)

    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0

    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def crop_detail_score(img: Image.Image, box: NormBox) -> float:
    px_box = normalized_to_pixel_box(box, img.width, img.height)
    crop = img.crop(px_box).convert("L")
    stat = ImageStat.Stat(crop)
    # Luminance variance is a simple, robust proxy for texture/detail richness.
    return float(stat.var[0])


def make_candidate_boxes(tile_ratio: float, stride_ratio: float) -> List[NormBox]:
    boxes: List[NormBox] = []
    tile_ratio = max(0.1, min(tile_ratio, 0.95))
    stride_ratio = max(0.05, min(stride_ratio, 0.9))

    x_steps = max(1, int(math.ceil((1.0 - tile_ratio) / stride_ratio)) + 1)
    y_steps = max(1, int(math.ceil((1.0 - tile_ratio) / stride_ratio)) + 1)

    for yi in range(y_steps):
        for xi in range(x_steps):
            x = min(1.0 - tile_ratio, xi * stride_ratio)
            y = min(1.0 - tile_ratio, yi * stride_ratio)
            boxes.append(NormBox(x=x, y=y, w=tile_ratio, h=tile_ratio))

    # Always include center crop candidate.
    center_xy = (1.0 - tile_ratio) / 2.0
    boxes.append(NormBox(x=center_xy, y=center_xy, w=tile_ratio, h=tile_ratio))
    return boxes


def select_aligned_tiles(
    img_a: Image.Image,
    img_b: Image.Image,
    tile_ratio: float,
    stride_ratio: float,
    max_tiles: int,
    iou_threshold: float,
) -> List[NormBox]:
    candidates = make_candidate_boxes(tile_ratio=tile_ratio, stride_ratio=stride_ratio)
    scored = []
    for box in candidates:
        score = (crop_detail_score(img_a, box) + crop_detail_score(img_b, box)) / 2.0
        scored.append((score, box))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected: List[NormBox] = []

    for _, box in scored:
        if any(iou(box, s) > iou_threshold for s in selected):
            continue
        selected.append(box)
        if len(selected) == max_tiles:
            break

    if not selected:
        selected.append(NormBox(x=0.25, y=0.25, w=0.5, h=0.5))

    # Keep output count stable for easier batching.
    while len(selected) < max_tiles:
        selected.append(selected[-1])

    return selected


def save_tile(img: Image.Image, box: NormBox, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    px_box = normalized_to_pixel_box(box, img.width, img.height)
    crop = img.crop(px_box)
    crop.save(out_path, quality=95)


def save_overview(img: Image.Image, out_path: str, max_side: int) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if max_side <= 0:
        img.save(out_path, quality=95)
        return

    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        resized = img
    else:
        scale = max_side / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        resized = img.resize(new_size, Image.Resampling.LANCZOS)
    resized.save(out_path, quality=95)


def build_user_prompt(num_tiles: int, using_overview: bool) -> str:
    parts = [BASE_PROMPT, EXAMPLE_BLOCK]
    if using_overview:
        parts.append(
            "The first two images are downsampled overview versions of Image A and Image B "
            "for global composition/tonality context.\n"
            "Image A (Overview): <INSERT_IMAGE_HERE>\n"
            "Image B (Overview): <INSERT_IMAGE_HERE>"
        )
    if num_tiles > 0:
        crop_lines = [
            f"Additional aligned crops are provided to preserve fine details without "
            f"downsampling ({num_tiles} crops per image). Use both full images for global "
            f"context and crops for local texture/noise/detail judgments."
        ]
        for i in range(num_tiles):
            crop_lines.append(f"Image A (Crop {i+1}): <INSERT_IMAGE_HERE>\nImage B (Crop {i+1}): <INSERT_IMAGE_HERE>")
        parts.append("\n".join(crop_lines))

    return "\n\n".join(parts)


def convert_dataset(
    input_path: str,
    output_path: str,
    images_root: str,
    tiles_dir: str,
    overviews_dir: str,
    overview_max_side: int,
    max_tiles: int,
    tile_ratio: float,
    stride_ratio: float,
    iou_threshold: float,
) -> None:
    records = load_jsonl(input_path)
    output_dir = os.path.dirname(output_path) or "."
    os.makedirs(output_dir, exist_ok=True)

    if os.path.isabs(tiles_dir):
        tiles_dir_abs = tiles_dir
    else:
        tiles_dir_abs = os.path.join(output_dir, tiles_dir)
    os.makedirs(tiles_dir_abs, exist_ok=True)

    if os.path.isabs(overviews_dir):
        overviews_dir_abs = overviews_dir
    else:
        overviews_dir_abs = os.path.join(output_dir, overviews_dir)
    os.makedirs(overviews_dir_abs, exist_ok=True)

    overview_cache: dict[str, str] = {}

    written = 0
    skipped = 0

    with open(output_path, "w", encoding="utf-8") as out:
        for idx, record in enumerate(records):
            image_a_rel = record.get("image_a")
            image_b_rel = record.get("image_b")
            if not image_a_rel or not image_b_rel:
                skipped += 1
                continue

            image_a = os.path.join(images_root, image_a_rel)
            image_b = os.path.join(images_root, image_b_rel)
            if not (os.path.exists(image_a) and os.path.exists(image_b)):
                skipped += 1
                continue

            try:
                img_a = load_rgb_exif_corrected(image_a)
                img_b = load_rgb_exif_corrected(image_b)

                # Build or reuse compact global-context images.
                if overview_max_side > 0:
                    key_a = os.path.abspath(image_a)
                    key_b = os.path.abspath(image_b)

                    if key_a not in overview_cache:
                        digest_a = hashlib.sha1(key_a.encode("utf-8")).hexdigest()[:12]
                        ov_a_abs = os.path.join(overviews_dir_abs, f"{digest_a}_{os.path.basename(image_a_rel)}")
                        save_overview(img_a, ov_a_abs, overview_max_side)
                        overview_cache[key_a] = os.path.relpath(ov_a_abs, output_dir)

                    if key_b not in overview_cache:
                        digest_b = hashlib.sha1(key_b.encode("utf-8")).hexdigest()[:12]
                        ov_b_abs = os.path.join(overviews_dir_abs, f"{digest_b}_{os.path.basename(image_b_rel)}")
                        save_overview(img_b, ov_b_abs, overview_max_side)
                        overview_cache[key_b] = os.path.relpath(ov_b_abs, output_dir)

                aligned_boxes: List[NormBox] = []
                if max_tiles > 0:
                    aligned_boxes = select_aligned_tiles(
                        img_a=img_a,
                        img_b=img_b,
                        tile_ratio=tile_ratio,
                        stride_ratio=stride_ratio,
                        max_tiles=max_tiles,
                        iou_threshold=iou_threshold,
                    )

                tile_images_a: List[str] = []
                tile_images_b: List[str] = []
                tile_boxes: List[dict] = []

                for tile_idx, box in enumerate(aligned_boxes):
                    tile_a_abs = os.path.join(tiles_dir_abs, f"{idx:07d}_a_{tile_idx}.jpg")
                    tile_b_abs = os.path.join(tiles_dir_abs, f"{idx:07d}_b_{tile_idx}.jpg")
                    tile_a_rel = os.path.relpath(tile_a_abs, output_dir)
                    tile_b_rel = os.path.relpath(tile_b_abs, output_dir)

                    save_tile(img_a, box, tile_a_abs)
                    save_tile(img_b, box, tile_b_abs)

                    tile_images_a.append(tile_a_rel)
                    tile_images_b.append(tile_b_rel)
                    tile_boxes.append({"x": box.x, "y": box.y, "w": box.w, "h": box.h})

            except Exception:
                skipped += 1
                continue

            full_images = [
                os.path.relpath(image_a, output_dir),
                os.path.relpath(image_b, output_dir),
            ]

            if overview_max_side > 0:
                image_sequence = [overview_cache[os.path.abspath(image_a)], overview_cache[os.path.abspath(image_b)]]
            else:
                image_sequence = [full_images[0], full_images[1]]

            # Keep image order fixed so the training loop can map Image A/B consistently.
            for ta, tb in zip(tile_images_a, tile_images_b):
                image_sequence.extend([ta, tb])

            prompt = build_user_prompt(
                num_tiles=len(tile_images_a),
                using_overview=overview_max_side > 0,
            )
            target_text = record.get("comparative_caption") or record.get("expected") or ""
            training_row = {
                "id": idx,
                "prompt": prompt,
                "target": target_text.strip(),
                "images": image_sequence,
                "metadata": {
                    "article_url": record.get("article_url", ""),
                    "device_a": record.get("device_a", ""),
                    "device_b": record.get("device_b", ""),
                    "image_a": image_a_rel,
                    "image_b": image_b_rel,
                    "overview_max_side": overview_max_side,
                    "tile_boxes": tile_boxes,
                },
            }

            if not training_row["target"]:
                skipped += 1
                continue

            out.write(json.dumps(training_row, ensure_ascii=True) + "\n")
            written += 1

    print(f"Wrote {written} training rows to {output_path}")
    print(f"Skipped {skipped} rows (missing assets or labels)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build finetuning dataset with full-frame + aligned detail crops."
    )
    parser.add_argument("--input", default="dataset/dataset.jsonl")
    parser.add_argument("--images-root", default="dxomark/images")
    parser.add_argument("--output", default="dataset/finetune_dataset.jsonl")
    parser.add_argument("--tiles-dir", default="tiles")
    parser.add_argument("--overviews-dir", default="overviews")
    parser.add_argument("--overview-max-side", type=int, default=1536)
    parser.add_argument("--max-tiles", type=int, default=2)
    parser.add_argument("--tile-ratio", type=float, default=0.35)
    parser.add_argument("--stride-ratio", type=float, default=0.2)
    parser.add_argument("--iou-threshold", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_dataset(
        input_path=args.input,
        output_path=args.output,
        images_root=args.images_root,
        tiles_dir=args.tiles_dir,
        overviews_dir=args.overviews_dir,
        overview_max_side=args.overview_max_side,
        max_tiles=args.max_tiles,
        tile_ratio=args.tile_ratio,
        stride_ratio=args.stride_ratio,
        iou_threshold=args.iou_threshold,
    )


if __name__ == "__main__":
    main()
