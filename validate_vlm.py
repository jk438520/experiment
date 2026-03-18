import argparse
import datetime as dt
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, cast

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from prompt_utils import build_prompt_messages as build_messages



def load_examples(path: str) -> List[dict]:
    resolved_path = path
    if not os.path.exists(resolved_path) and resolved_path.endswith(".json"):
        fallback = resolved_path + "l"
        if os.path.exists(fallback):
            resolved_path = fallback

    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Validation examples not found: {path}")

    if resolved_path.endswith(".jsonl"):
        rows: List[dict] = []
        with open(resolved_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    with open(resolved_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("examples"), list):
        return data["examples"]

    raise ValueError(f"Unsupported examples format in {resolved_path}")


def now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat() + "Z"


def sanitize_example_id(raw_value: Any, idx: int) -> str:
    if raw_value is None:
        return f"{idx:03d}"
    text = str(raw_value).strip()
    if not text:
        return f"{idx:03d}"
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in text)


def ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def write_text(path: str, content: str) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def write_json(path: str, payload: Any) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)


def write_jsonl(path: str, rows: List[dict]) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")




def infer_text(
    model: Any,
    processor: Any,
    prompt: str,
    image_paths_abs: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    image_min_pixels: int | None,
    image_max_pixels: int | None,
) -> str:
    images: List[Image.Image] = []
    for path in image_paths_abs:
        with Image.open(path) as img:
            images.append(img.convert("RGB"))

    messages = build_messages(prompt=prompt, num_images=len(images))
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    model_inputs = processor(
        text=[prompt_text],
        images=[images],
        return_tensors="pt",
        padding=True,
        truncation=False,
        min_pixels=image_min_pixels,
        max_pixels=image_max_pixels,
    )

    model_device = torch.device("cuda")
    model_inputs = {k: v.to(model_device) for k, v in model_inputs.items()}

    do_sample = temperature > 0.0
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": processor.tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        output_ids = model.generate(**model_inputs, **gen_kwargs)

    generated_ids = output_ids[0, model_inputs["input_ids"].shape[1] :]
    text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return text if text else "<empty prediction>"


def infer_batch_text(
    model: Any,
    processor: Any,
    prompts: List[str],
    image_paths_abs_batch: List[List[str]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    image_min_pixels: int | None,
    image_max_pixels: int | None,
) -> List[str]:
    images_batch: List[List[Image.Image]] = []
    for paths in image_paths_abs_batch:
        images: List[Image.Image] = []
        for path in paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))
        images_batch.append(images)

    prompt_texts: List[str] = []
    for prompt, images in zip(prompts, images_batch):
        messages = build_messages(prompt=prompt, num_images=len(images))
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_texts.append(prompt_text)

    model_inputs = processor(
        text=prompt_texts,
        images=images_batch,
        return_tensors="pt",
        padding=True,
        truncation=False,
        min_pixels=image_min_pixels,
        max_pixels=image_max_pixels,
    )

    model_device = torch.device("cuda")
    model_inputs = {k: v.to(model_device) for k, v in model_inputs.items()}

    do_sample = temperature > 0.0
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": processor.tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        output_ids = model.generate(**model_inputs, **gen_kwargs)

    input_lengths = model_inputs["attention_mask"].sum(dim=1).tolist()
    predictions: List[str] = []
    for row_idx, input_len in enumerate(input_lengths):
        generated_ids = output_ids[row_idx, int(input_len) :]
        text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        predictions.append(text if text else "<empty prediction>")

    return predictions


@dataclass
class ExampleAssets:
    example_id: str
    expected: str
    prompt: str
    image_paths_for_model_abs: List[str]
    image_a_rel: str
    image_b_rel: str
    processed_entries: List[dict]
    prompt_rel: str
    expected_rel: str
    prediction_rel: str


def prepare_assets_for_example(
    example: dict,
    idx: int,
    output_dir: str,
    examples_dir: str,
) -> ExampleAssets:
    example_id = sanitize_example_id(example.get("id"), idx)

    ex_root_abs = os.path.join(output_dir, "examples", example_id)
    os.makedirs(ex_root_abs, exist_ok=True)

    expected = str(example.get("target", "")).strip()
    prompt = example.get("prompt", "")
    
    images_rel = example.get("images", [])
    image_paths_for_model_abs = [os.path.normpath(os.path.join(examples_dir, p)) for p in images_rel]
    
    if len(images_rel) >= 2:
        image_a_rel = images_rel[0]
        image_b_rel = images_rel[1]
    else:
        image_a_rel = ""
        image_b_rel = ""
    
    processed_entries = []
    for i, p_abs in enumerate(image_paths_for_model_abs):
        if i == 0:
            label = "overview_a"
        elif i == 1:
            label = "overview_b"
        elif i % 2 == 0:
            label = f"tile_a_{(i - 2) // 2}"
        else:
            label = f"tile_b_{(i - 2) // 2}"
        processed_entries.append({"path": os.path.relpath(p_abs, output_dir), "label": label})

    prompt_abs = os.path.join(ex_root_abs, "prompt.txt")
    expected_abs = os.path.join(ex_root_abs, "expected.txt")
    prediction_abs = os.path.join(ex_root_abs, "prediction.txt")

    write_text(prompt_abs, prompt)
    write_text(expected_abs, expected)

    return ExampleAssets(
        example_id=example_id,
        expected=expected,
        prompt=prompt,
        image_paths_for_model_abs=image_paths_for_model_abs,
        image_a_rel=image_a_rel,
        image_b_rel=image_b_rel,
        processed_entries=processed_entries,
        prompt_rel=os.path.relpath(prompt_abs, output_dir),
        expected_rel=os.path.relpath(expected_abs, output_dir),
        prediction_rel=os.path.relpath(prediction_abs, output_dir),
    )


def render_html(manifest: dict) -> str:
    manifest_json = json.dumps(manifest, ensure_ascii=True).replace("</script>", "<\\/script>")
    return f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Validation Viewer</title>
  <style>
    :root {{
      --bg: #0a0d12;
      --panel: #121922;
      --panel2: #1b2633;
      --text: #e8edf2;
      --muted: #9fb0bf;
      --line: #2e3e52;
      --accent: #82d173;
      --warn: #f39c6b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      color: var(--text);
      background:
        radial-gradient(1400px 700px at 0% -10%, #1b2738 0%, transparent 65%),
        radial-gradient(1200px 600px at 100% 0%, #132231 0%, transparent 60%),
        var(--bg);
      min-height: 100vh;
    }}
    .wrap {{ max-width: 1500px; margin: 0 auto; padding: 16px; }}
    .top {{ display: grid; grid-template-columns: 1fr auto; gap: 12px; margin-bottom: 12px; }}
    .title {{ font-size: 24px; font-weight: 800; letter-spacing: 0.3px; }}
    .muted {{ color: var(--muted); font-size: 13px; }}
    .controls {{
      display: flex;
      gap: 8px;
      align-items: center;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 8px;
    }}
    button {{
      border: 1px solid var(--line);
      background: var(--panel2);
      color: var(--text);
      padding: 8px 12px;
      border-radius: 9px;
      cursor: pointer;
    }}
    button:hover {{ border-color: var(--accent); }}
    #counter {{ min-width: 90px; text-align: center; color: var(--muted); }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    .card {{
      background: rgba(18, 25, 34, 0.9);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 12px;
    }}
    .card h3 {{ margin: 0 0 8px 0; font-size: 14px; text-transform: uppercase; color: var(--muted); }}
    .img-box {{ background: #060a10; border-radius: 10px; padding: 8px; }}
    .img-box img {{ width: 100%; max-height: 420px; object-fit: contain; display: block; }}
    .mono {{
      white-space: pre-wrap;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      line-height: 1.45;
      font-size: 13px;
      background: #0d141e;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px;
    }}
    .expect {{ border-left: 4px solid var(--accent); }}
    .pred {{ border-left: 4px solid var(--warn); }}
    .assets {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }}
    .asset img {{ width: 100%; height: 160px; object-fit: cover; border-radius: 8px; border: 1px solid var(--line); }}
    @media (max-width: 1000px) {{
      .top {{ grid-template-columns: 1fr; }}
      .grid {{ grid-template-columns: 1fr; }}
      .assets {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
  </style>
</head>
<body>
  <div class=\"wrap\">
    <div class=\"top\">
      <div>
        <div class=\"title\">Validation Viewer</div>
        <div class=\"muted\" id=\"meta\">Loading...</div>
      </div>
      <div class=\"controls\">
        <button id=\"prev\">Prev</button>
        <div id=\"counter\">0 / 0</div>
        <button id=\"next\">Next</button>
      </div>
    </div>

    <div class=\"grid\">
      <div class=\"card\">
        <h3>Image A</h3>
        <div class=\"img-box\"><img id=\"imgA\" /></div>
      </div>
      <div class=\"card\">
        <h3>Image B</h3>
        <div class=\"img-box\"><img id=\"imgB\" /></div>
      </div>

      <div class=\"card\">
        <h3>Expected</h3>
        <div id=\"expected\" class=\"mono expect\"></div>
      </div>
      <div class=\"card\">
        <h3>Prediction</h3>
        <div id=\"prediction\" class=\"mono pred\"></div>
      </div>

      <div class=\"card\" style=\"grid-column: 1 / -1;\">
        <h3>Prompt</h3>
        <div id=\"prompt\" class=\"mono\"></div>
      </div>

      <div class=\"card\" style=\"grid-column: 1 / -1;\">
        <h3>Processed Assets</h3>
        <div id=\"assets\" class=\"assets\"></div>
      </div>
    </div>
  </div>

  <script>
    const manifest = {manifest_json};
    let idx = 0;

    function assetHtml(path, label) {{
      return `<div class=\"asset\"><img src=\"${{path}}\" alt=\"${{label}}\" /><div class=\"muted\">${{label}}</div></div>`;
    }}

    function render() {{
      if (!manifest || !manifest.examples || manifest.examples.length === 0) {{
        document.getElementById('meta').textContent = 'No examples found.';
        return;
      }}

      const ex = manifest.examples[idx];
      document.getElementById('meta').textContent = `${{manifest.model_id}} | examples: ${{manifest.examples.length}} | created: ${{manifest.created_at}}`;
      document.getElementById('counter').textContent = `${{idx + 1}} / ${{manifest.examples.length}}`;
      document.getElementById('imgA').src = ex.assets.image_a;
      document.getElementById('imgB').src = ex.assets.image_b;
      document.getElementById('expected').textContent = ex.expected || '';
      document.getElementById('prediction').textContent = ex.prediction || '';
      document.getElementById('prompt').textContent = ex.prompt || '';

      const items = [];
      for (const p of ex.assets.processed) {{
        items.push(assetHtml(p.path, p.label));
      }}
      document.getElementById('assets').innerHTML = items.join('');
    }}

    function prev() {{
      if (!manifest.examples || manifest.examples.length === 0) return;
      idx = (idx - 1 + manifest.examples.length) % manifest.examples.length;
      render();
    }}

    function next() {{
      if (!manifest.examples || manifest.examples.length === 0) return;
      idx = (idx + 1) % manifest.examples.length;
      render();
    }}

    document.getElementById('prev').addEventListener('click', prev);
    document.getElementById('next').addEventListener('click', next);
    document.addEventListener('keydown', (e) => {{
      if (e.key === 'ArrowLeft') prev();
      if (e.key === 'ArrowRight') next();
    }});

    render();
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run validation inference and build an HTML inspection report.")
    parser.add_argument("--model-id", default="TianheWu/VisualQuality-R1-7B")
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--examples", default="eval/prepared/validation_examples.jsonl")
    parser.add_argument("--images-root", default="eval/images")
    parser.add_argument("--output-dir", default=None, help="Defaults to eval/runs/<timestamp>")



    parser.add_argument("--image-min-pixels", type=int, default=262144)
    parser.add_argument("--image-max-pixels", type=int, default=786432)

    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--skip-inference", action="store_true")

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--flash-attn", action="store_true")
    parser.add_argument("--infer-batch-size", type=int, default=1, help="Number of examples to generate per forward pass")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.bf16 and args.fp16:
        raise ValueError("Use only one of --bf16 / --fp16")
    if args.infer_batch_size < 1:
        raise ValueError("--infer-batch-size must be >= 1")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for validate_vlm.py, but no CUDA device is available.")

    run_dir = args.output_dir
    if not run_dir:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join("eval", "runs", stamp)

    os.makedirs(run_dir, exist_ok=True)

    examples = load_examples(args.examples)
    examples = sorted(examples, key=lambda x: str(x.get("id", "")))

    processor = None
    model = None
    if not args.skip_inference:
        processor = AutoProcessor.from_pretrained(args.model_id, padding_side="left", use_fast=False)
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

        dtype = torch.float32
        if args.bf16:
            dtype = torch.bfloat16
        elif args.fp16:
            dtype = torch.float16

        model_kwargs: Dict[str, Any] = {
            "dtype": dtype,
        }
        if args.flash_attn:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        model = AutoModelForImageTextToText.from_pretrained(args.model_id, **model_kwargs)

        if args.lora_adapter:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError(
                    "LoRA adapter was provided, but 'peft' is not installed. Install it with: pip install peft"
                ) from exc
            model = PeftModel.from_pretrained(model, args.lora_adapter)

        model = cast(Any, model).to("cuda")
        model.eval()

    rows_for_results: List[dict] = []
    rows_for_manifest: List[dict] = []
    pending_assets: List[ExampleAssets] = []

    def flush_pending() -> None:
        if not pending_assets:
            return

        if args.skip_inference:
            predictions = ["<inference skipped>"] * len(pending_assets)
        elif len(pending_assets) == 1:
            single = pending_assets[0]
            predictions = [
                infer_text(
                    model=model,
                    processor=processor,
                    prompt=single.prompt,
                    image_paths_abs=single.image_paths_for_model_abs,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    image_min_pixels=args.image_min_pixels,
                    image_max_pixels=args.image_max_pixels,
                )
            ]
        else:
            predictions = infer_batch_text(
                model=model,
                processor=processor,
                prompts=[a.prompt for a in pending_assets],
                image_paths_abs_batch=[a.image_paths_for_model_abs for a in pending_assets],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                image_min_pixels=args.image_min_pixels,
                image_max_pixels=args.image_max_pixels,
            )

        for assets, prediction in zip(pending_assets, predictions):
            write_text(os.path.join(run_dir, assets.prediction_rel), prediction)

            metadata = {
                "camera_a": "Image A",
                "camera_b": "Image B",
                "expected_raw": "",
            }

            example = examples_by_id[assets.example_id]
            metadata = {
                "camera_a": example.get("camera_a", "Image A"),
                "camera_b": example.get("camera_b", "Image B"),
                "expected_raw": example.get("expected_raw", ""),
            }

            example_row = {
                "id": assets.example_id,
                "expected": assets.expected,
                "prediction": prediction,
                "prompt": assets.prompt,
                "assets": {
                    "image_a": assets.image_a_rel,
                    "image_b": assets.image_b_rel,
                    "processed": assets.processed_entries,
                    "prompt": assets.prompt_rel,
                    "expected": assets.expected_rel,
                    "prediction": assets.prediction_rel,
                },
                "metadata": metadata,
            }

            rows_for_results.append(example_row)
            rows_for_manifest.append(example_row)

        pending_assets.clear()

    examples_by_id: Dict[str, dict] = {}
    examples_dir = os.path.dirname(os.path.abspath(args.examples))

    for idx, example in enumerate(examples):
        assets = prepare_assets_for_example(
            example=example,
            idx=idx,
            output_dir=run_dir,
            examples_dir=examples_dir,
        )
        examples_by_id[assets.example_id] = example

        pending_assets.append(assets)
        if len(pending_assets) >= args.infer_batch_size:
            flush_pending()

        print(f"[{idx + 1}/{len(examples)}] processed example {assets.example_id}")

    flush_pending()

    write_jsonl(os.path.join(run_dir, "results.jsonl"), rows_for_results)

    manifest = {
        "created_at": now_utc_iso(),
        "model_id": args.model_id,
        "lora_adapter": args.lora_adapter,
        "num_examples": len(rows_for_manifest),
        "examples": rows_for_manifest,
        "config": {

            "image_min_pixels": args.image_min_pixels,
            "image_max_pixels": args.image_max_pixels,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "skip_inference": args.skip_inference,
        },
    }

    write_json(os.path.join(run_dir, "manifest.json"), manifest)
    write_text(os.path.join(run_dir, "index.html"), render_html(manifest))

    print(f"Saved run artifacts to: {run_dir}")
    print(f"Open viewer: {os.path.join(run_dir, 'index.html')}")


if __name__ == "__main__":
    main()
