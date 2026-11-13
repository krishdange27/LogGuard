import pytest


@pytest.fixture(autouse=True)
def mock_api_model(monkeypatch):
    import app.main as api

    class FakeScorer:
        def __init__(self, model_name=None, threshold_path=None):
            self.model_name = model_name or "test-model"
            self.threshold = 0.5703533100632002
            self.max_length = 405
            self.device = "cpu"

        def predict(self, token_ids):
            return {
                "anomaly_score": 0.2,
                "threshold": self.threshold,
                "prediction": "Normal",
            }

    class FakePreprocessor:
        def __init__(self, model_name=None):
            pass

        def encode(self, event_sequence):
            if not event_sequence or not event_sequence.strip():
                raise ValueError("Event sequence cannot be empty.")
            return [50277, 17, 1227, 740]

    monkeypatch.setattr(api, "HDFSAnomalyScorer", FakeScorer)
    monkeypatch.setattr(api, "HDFSPreprocessor", FakePreprocessor)
