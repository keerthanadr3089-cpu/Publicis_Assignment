from PIL import Image
import torch

from services.caption_service import get_caption_model

model, processor, device = get_caption_model()


def generate_caption(image_path):
    image = Image.open(image_path).convert("RGB")

    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(**inputs)

    caption = processor.decode(output[0], skip_special_tokens=True)

    return caption


def generate_explanation(query, image_path):
    caption = generate_caption(image_path)

    explanation = f"""
    The image is relevant because it shows {caption},
    which matches the query '{query}'.
    """

    return explanation.strip()