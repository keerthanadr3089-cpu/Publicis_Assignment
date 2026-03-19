import os
import torch
import numpy as np
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import faiss
from services.model_service import get_model

model, processor, device = get_model()

print(f"Using device: {device}")

image_folder = os.path.join("images")

if not os.path.exists(image_folder):
    raise ValueError(f"Image folder not found: {image_folder}")

files = os.listdir(image_folder)

print("Image folder:", image_folder)
print("Total files found:", len(files))

image_paths = []
embeddings = []

print("Generating embeddings...")

for img_name in tqdm(files):
    try:
        img_path = os.path.join(image_folder, img_name)
        image = Image.open(img_path)
        image.verify()

        image = Image.open(img_path).convert("RGB")

        inputs = processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)

        with torch.no_grad():
            vision_outputs = model.vision_model(pixel_values=pixel_values)
            image_features = vision_outputs.pooler_output

            image_features = model.visual_projection(image_features)

            image_features = image_features.cpu().numpy()

            embeddings.append(image_features.squeeze())
            image_paths.append(img_path)

    except UnidentifiedImageError:
        print(f"Skipped Currupted Images: {img_name}")

    except Exception as e:
        print(f"Error processing {img_name}: {e}")

if len(embeddings) == 0:
    raise ValueError("No embeddings generated. Check your images.")

# Stack embeddings
embeddings = np.vstack(embeddings)

print("Embeddings shape:", embeddings.shape)

if embeddings.ndim != 2:
    raise ValueError(f"Invalid embeddings shape: {embeddings.shape}")

#Normalise
faiss.normalize_L2(embeddings)

#Create FAISS Index
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

os.makedirs("embeddings", exist_ok=True)

faiss.write_index(index, "embeddings/faiss_index.index")
np.save("embeddings/image_paths.npy", np.array(image_paths))

print("Embeddings generated and saved successfully!")