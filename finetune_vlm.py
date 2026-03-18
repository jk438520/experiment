import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)

from prompt_utils import build_prompt_messages


def load_jsonl(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class PairComparisonDataset(Dataset):
    def __init__(self, dataset_path: str):
        self.rows = load_jsonl(dataset_path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


@dataclass
class VLMCollator:
    processor: Any
    data_root: str
    max_length: int
    image_min_pixels: int | None
    image_max_pixels: int | None

    def _load_images(self, rel_paths: List[str]) -> List[Image.Image]:
        out: List[Image.Image] = []
        for rel_path in rel_paths:
            abs_path = os.path.join(self.data_root, rel_path)
            with Image.open(abs_path) as img:
                out.append(img.convert("RGB"))
        return out

    def _build_prompt(self, prompt: str, num_images: int) -> str:
        messages = build_prompt_messages(prompt, num_images)
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def __call__(self, batch: List[dict]) -> Dict[str, torch.Tensor]:
        prompts: List[str] = []
        full_texts: List[str] = []
        image_batches: List[List[Image.Image]] = []

        for item in batch:
            images = self._load_images(item["images"])
            prompt = self._build_prompt(item["prompt"], len(images))
            target = item["target"].strip()
            if not target:
                target = "no obvious quality difference"

            # Keep training objective causal: model learns to continue prompt with target text.
            full_text = prompt + target + self.processor.tokenizer.eos_token
            prompts.append(prompt)
            full_texts.append(full_text)
            image_batches.append(images)

        model_inputs = self.processor(
            text=full_texts,
            images=image_batches,
            return_tensors="pt",
            padding=True,
            truncation=False,
            min_pixels=self.image_min_pixels,
            max_pixels=self.image_max_pixels,
        )

        labels = model_inputs["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        prompt_tokenized = self.processor.tokenizer(
            prompts,
            add_special_tokens=False,
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )

        for i, prompt_ids in enumerate(prompt_tokenized["input_ids"]):
            cut = min(len(prompt_ids), labels.size(1))
            labels[i, :cut] = -100

        model_inputs["labels"] = labels
        return model_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finetune a VLM for pairwise image quality comparison.")
    parser.add_argument("--model-id", default="TianheWu/VisualQuality-R1-7B")
    parser.add_argument("--dataset", default="dataset/finetune_dataset.jsonl")
    parser.add_argument("--data-root", default="dataset")
    parser.add_argument("--output-dir", default="runs/vqr1-vl-vqa")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--image-min-pixels", type=int, default=262144, help="Minimum pixels per image for processor dynamic resize")
    parser.add_argument("--image-max-pixels", type=int, default=786432, help="Maximum pixels per image for processor dynamic resize")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing to lower memory usage")
    parser.add_argument("--flash-attn", action="store_true", help="Use FlashAttention 2 when available")
    parser.add_argument("--dataloader-workers", type=int, default=0)
    parser.add_argument("--use-lora", action="store_true", help="Enable PEFT LoRA finetuning")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        help="Module name suffixes to adapt with LoRA",
    )
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--report-to", choices=["none", "wandb"], default="none")
    parser.add_argument("--wandb-project", default="vlm-quality-finetune")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.bf16 and args.fp16:
        raise ValueError("Use only one of --bf16 / --fp16")

    if args.report_to == "wandb":
        try:
            import wandb  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "wandb reporting was requested, but the 'wandb' package is not installed. "
                "Install it with: pip install wandb"
            ) from exc
        os.environ["WANDB_PROJECT"] = args.wandb_project
        if args.wandb_entity:
            os.environ["WANDB_ENTITY"] = args.wandb_entity

    processor = AutoProcessor.from_pretrained(args.model_id, padding_side="left", use_fast=False)

    model_kwargs = {
        "dtype": torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
        "device_map": "auto",
    }
    if args.flash_attn:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForImageTextToText.from_pretrained(args.model_id, **model_kwargs)

    if args.use_lora:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "LoRA was requested, but the 'peft' package is not installed. "
                "Install it with: pip install peft"
            ) from exc

        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    dataset = PairComparisonDataset(args.dataset)
    collator = VLMCollator(
        processor=processor,
        data_root=args.data_root,
        max_length=args.max_length,
        image_min_pixels=args.image_min_pixels,
        image_max_pixels=args.image_max_pixels,
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if args.use_lora and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.config.use_cache = False

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_steps=10,
        save_total_limit=2,
        bf16=args.bf16,
        fp16=args.fp16,
        remove_unused_columns=False,
        report_to=[args.report_to] if args.report_to != "none" else [],
        run_name=args.run_name,
        dataloader_num_workers=args.dataloader_workers,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
