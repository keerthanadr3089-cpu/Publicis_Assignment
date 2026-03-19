from fastapi import FastAPI
from pydantic import BaseModel
from services.search_service import search_images
from services.explaination_service import generate_explanation

app = FastAPI(title="Image Search API")

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

@app.get("/")
def home():
    return {"message": "Image Search API is running 🚀"}

@app.post("/search")
def search(request: SearchRequest):

    results = search_images(request.query, request.top_k)

    enriched_results = []

    for r in results:
        explanation = generate_explanation(request.query, r["image_path"])

        enriched_results.append({
            "image_path": r["image_path"],
            "score": r["score"],
            "explanation": explanation
        })

    return {
        "query": request.query,
        "results": enriched_results
    }