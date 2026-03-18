import json
import os
import time
import argparse
from urllib.parse import urlparse
import itertools
import random
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from tqdm import tqdm

# Global variables for model and processor
model = None
processor = None

def init_model(model_id="Qwen/Qwen3-VL-8B-Instruct"):
    global model, processor
    print(f"Loading local model {model_id}...")
    processor = AutoProcessor.from_pretrained(model_id, padding_side='left')
    # Load with bfloat16 and FlashAttention-2 for maximum speed on A100
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        # attn_implementation="flash_attention_2",
        device_map="cuda"
    )
    print("Model loaded successfully!")

def extract_scene_key(url, article_url):
    path = urlparse(url).path
    filename = path.split("/")[-1]
    
    parts = filename.split("_")
    if len(parts) > 1:
        scene_name = parts[0]
    else:
        scene_name = filename.split(".")[0]
        
    return f"{article_url}::{scene_name}"

def generate_comparative_captions_batch(pairs_batch):
    if model is None or processor is None:
        return ["MODEL_NOT_LOADED"] * len(pairs_batch)
        
    user_prompt = """Convert the following two image captions into a concise comparative list. 
The output should directly compare Image A and Image B using short bullet-like phrases on separate lines (no markdown bullet points, just text).
Do not mention specific device names (like Apple or Samsung), ONLY refer to them as "Image A" or "Image B".

Examples of desired output format:
higher noise on Image B
worse details on Image A
uneven structure on Image B
good dynamic range on both images
good colors on both images
blurred structure on Image B
darker and falls into red tones face on Image A
smaller saturation on background on Image A

Here are the captions to compare:
Caption for Image A: "{caption_a}"
Caption for Image B: "{caption_b}"

Output your comparison below:
"""
    
    texts = []
    for a, b in pairs_batch:
        msg = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt.format(caption_a=a["caption"], caption_b=b["caption"])}
                ]
            }
        ]
        text = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        texts.append(text)
    
    inputs = processor(
        text=texts,
        return_tensors="pt",
        padding=True
    ).to(model.device)
    
    try:
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False, # greedy decoding for consistency
        )
        
        # Strip input tokens from generation
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, outputs)
        ]
        
        contents = processor.batch_decode(generated_ids, skip_special_tokens=True)
        return [c.strip() for c in contents]
    except Exception as e:
        print(f"Error calling local model: {e}")
        return ["ERROR_GENERATING_CAPTION"] * len(pairs_batch)

def main():
    parser = argparse.ArgumentParser(description="Prepare dataset by grouping and processing captions.")
    parser.add_argument("--dry-run", action="store_true", help="Print stats and exit without calling LLM or saving")
    parser.add_argument("--max-pairs", type=int, default=None, help="Maximum number of pairs to process (for testing)")
    parser.add_argument("--input", type=str, default="dxomark/dataset_cleaned.jsonl")
    parser.add_argument("--output", type=str, default="dataset/dataset.jsonl")
    args = parser.parse_args()

    # Step 1: Group
    groups = {}
    with open(args.input, "r") as f:
        for line in f:
            data = json.loads(line)
            key = extract_scene_key(data["image_url"], data["article_url"])
            if key not in groups:
                groups[key] = []
            groups[key].append(data)

    valid_groups = {k: v for k, v in groups.items() if len(v) > 1}
    
    # Step 2: Extract Pairs
    pairs = []
    for key, items in valid_groups.items():
        # Generate all 2-combinations for this scene
        for a, b in itertools.combinations(items, 2):
            pairs.append((a, b))

    print(f"Found {len(groups)} total groups, {len(valid_groups)} groups with multiple images.")
    print(f"Generated {len(pairs)} image pairs.")
    
    # Add 30% A vs A comparisons
    if pairs:
        target_same_pairs = int(len(pairs) * 0.3 / 0.7)
        all_valid_items = []
        for items in valid_groups.values():
            all_valid_items.extend(items)
        
        random.seed(42)
        same_items = random.choices(all_valid_items, k=target_same_pairs)
        
        same_pairs = []
        img_dir = "dxomark/images"
        for item in tqdm(same_items, desc="Cropping A vs A images"):
            orig_name = item["image"]
            cropped_name = "cropped_" + orig_name
            orig_path = os.path.join(img_dir, orig_name)
            new_path = os.path.join(img_dir, cropped_name)
            
            if not os.path.exists(new_path) and os.path.exists(orig_path):
                try:
                    with Image.open(orig_path) as img:
                        w, h = img.size
                        # crop 10 pixels from all sides
                        if w > 20 and h > 20:
                            cropped = img.crop((10, 10, w - 10, h - 10))
                            cropped.save(new_path)
                        else:
                            # skip cropping if image is too small
                            pass
                except Exception as e:
                    print(f"Warning: Failed to crop {orig_path}: {e}")
            
            a = item
            b = item.copy()
            b["image"] = cropped_name
            same_pairs.append((a, b))
            
        pairs.extend(same_pairs)
        random.shuffle(pairs)
        print(f"Added {len(same_pairs)} A vs A pairs.")

    if args.dry_run:
        print("Dry run complete. Sample pair:")
        sample_a, sample_b = pairs[0]
        print(f"  Image A: {sample_a['image']} - {sample_a['caption']}")
        print(f"  Image B: {sample_b['image']} - {sample_b['caption']}")
        return

    # Check if we should load the model
    if not args.dry_run:
        init_model()

    # Create output dir
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Step 3 & 4: Process and Save
    pairs_to_process = pairs[:args.max_pairs] if args.max_pairs else pairs
    processed_count = 0
    batch_size = 16 # Adjust this based on A100 VRAM limits
    
    # Needs padding token for batched generation if not set
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        
    with open(args.output, "w") as f:
        for i in tqdm(range(0, len(pairs_to_process), batch_size), desc="Processing Batches"):
            batch = pairs_to_process[i:i+batch_size]
            comparative_caps = generate_comparative_captions_batch(batch)
            
            for (a, b), comp_cap in zip(batch, comparative_caps):
                out_data = {
                    "image_a": a["image"],
                    "image_b": b["image"],
                    "device_a": a["device"],
                    "device_b": b["device"],
                    "original_caption_a": a["caption"],
                    "original_caption_b": b["caption"],
                    "comparative_caption": comp_cap,
                    "article_url": a["article_url"]
                }
                f.write(json.dumps(out_data) + "\n")
                
            f.flush()
            processed_count += len(batch)
            
            if processed_count % (batch_size * 2) == 0:
                print(f"Processed {processed_count}/{len(pairs_to_process)} pairs...")

    print(f"Done! Processed {processed_count} pairs and saved to {args.output}")

if __name__ == "__main__":
    main()
