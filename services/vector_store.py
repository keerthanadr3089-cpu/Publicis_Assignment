import faiss
import numpy as np

print("Loading FAISS index")

index = faiss.read_index("embeddings/faiss_index.index")
image_paths = np.load("embeddings/image_paths.npy", allow_pickle=True)

print("FAISS loaded")

def get_vector_store():
    return index, image_paths