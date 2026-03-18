from finetune_vlm import VLMCollator
import argparse
from unittest.mock import MagicMock

class MockTokenizer:
    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "</s>"

class MockProcessor:
    tokenizer = MockTokenizer()
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        out = ""
        for m in messages:
            for p in m["content"]:
                if p["type"] == "text":
                    out += p["text"]
                elif p["type"] == "image":
                    out += "<image>"
        return out

processor = MockProcessor()
collator = VLMCollator(processor=processor, data_root="dataset", max_length=100, image_min_pixels=None, image_max_pixels=None)

prompt_new = "Some intro.\nImage A (Overview): <INSERT_IMAGE_HERE>\nImage B (Overview): <INSERT_IMAGE_HERE>\nCrops...\nImage A (Crop 1): <INSERT_IMAGE_HERE>\nImage B (Crop 1): <INSERT_IMAGE_HERE>"
print("TEST NEW FORMAT:")
print(collator._build_prompt(prompt_new, 4))

prompt_old = "Some old prompt without explicit tags."
print("\nTEST OLD FORMAT:")
print(collator._build_prompt(prompt_old, 2))

