from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200

def test_search():
    response = client.post("/search", json={
        "query": "dog",
        "top_k": 2
    })

    assert response.status_code == 200
    data = response.json()

    assert "results" in data
    assert len(data["results"]) > 0