from typing import Dict, List

def build_prompt_messages(prompt: str, num_images: int) -> List[dict]:
    """
    Builds the message content list required for HuggingFace vision-language models,
    handling the explicit `<INSERT_IMAGE_HERE>` markers by interleaving `{"type": "image"}` slots.
    """
    msg_content: List[Dict[str, str]] = []

    # If the prompt uses explicit <INSERT_IMAGE_HERE> markers, split by them
    if "<INSERT_IMAGE_HERE>" in prompt:
        parts = prompt.split("<INSERT_IMAGE_HERE>")
        if len(parts) - 1 != num_images:
            raise ValueError(f"Expected {num_images} images but found {len(parts) - 1} <INSERT_IMAGE_HERE> tags.")

        for i in range(num_images):
            if parts[i]:
                msg_content.append({"type": "text", "text": parts[i]})
            msg_content.append({"type": "image"})

        if parts[-1]:
            msg_content.append({"type": "text", "text": parts[-1]})
    else:
        # Fallback to appending images at the end
        msg_content.append({"type": "text", "text": prompt})
        for _ in range(num_images):
            msg_content.append({"type": "image"})

    return [{"role": "user", "content": msg_content}]
