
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


def test_missing_sequence_rejected():
    with TestClient(app) as client:
        response = client.post("/predict", json={})
        assert response.status_code == 422


def test_metrics_endpoint():
    with TestClient(app) as client:
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "logguard_sessions_processed_total" in response.text


def test_prediction_updates_metrics():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={
                "event_sequence": "E5 E22 E5 E5 E11 E9 E5 E22 E5 E11 E9 E5 E5 E22"
            },
        )

        assert response.status_code == 200
        assert response.json()["prediction"] in {"Normal", "Anomaly"}

        metrics_response = client.get("/metrics")
        assert response.json()["prediction"] in metrics_response.text
