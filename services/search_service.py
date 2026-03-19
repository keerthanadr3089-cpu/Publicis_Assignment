import faiss
import torch
import numpy as np

from services.model_service import get_model
from services.vector_store import get_vector_store

# Load once
model, processor, device = get_model()
index, image_paths = get_vector_store()


def search_images(query, top_k=5):
    #Text embeddings
    inputs = processor(text=[query], return_tensors="pt", padding=True)

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        text_outputs = model.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = text_outputs.pooler_output

        text_features = model.text_projection(text_features)

    text_features = text_features.cpu().numpy()

    faiss.normalize_L2(text_features)

    scores, indices = index.search(text_features, top_k)

    results = []
    for i, idx in enumerate(indices[0]):
        results.append({
            "image_path": image_paths[idx],
            "score": float(scores[0][i])
        })

    return results

if __name__ == "__main__":
    query = input("Enter query: ")
    results = search_images(query)

    print("\nTop Results:\n")
    for r in results:
        print(r)