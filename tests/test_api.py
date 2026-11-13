from fastapi.testclient import TestClient
from app.main import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


def test_model_info():
    with TestClient(app) as client:
        response = client.get("/model-info")
        assert response.status_code == 200
        assert "threshold" in response.json()


def test_empty_sequence_rejected():
    with TestClient(app) as client:
        response = client.post("/predict", json={"event_sequence": ""})
        assert response.status_code == 422
