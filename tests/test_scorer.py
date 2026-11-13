
from types import SimpleNamespace

import pytest
import torch

from src.scorer import HDFSAnomalyScorer


class FakeModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids):
        batch_size, sequence_length = input_ids.shape

        logits = torch.zeros(
            batch_size,
            sequence_length,
            50278,
            device=input_ids.device,
        )

        return SimpleNamespace(logits=logits)


@pytest.fixture
def scorer(monkeypatch):
    monkeypatch.setattr(
        "src.scorer.AutoModelForCausalLM.from_pretrained",
        lambda *args, **kwargs: FakeModel(),
    )

    return HDFSAnomalyScorer()

def test_short_sequence_returns_score(scorer):
    score = scorer.calculate_nll([50277, 17, 1227, 740])
    assert score >= 0


def test_short_sequence_prediction(scorer):
    result = scorer.predict([50277, 17, 1227, 740])
    assert result["prediction"] in {"Normal", "Anomaly"}
    assert result["threshold"] == scorer.threshold


def test_rejects_too_short_sequence(scorer):
    with pytest.raises(ValueError):
        scorer.calculate_nll([50277])


def test_long_sequence_returns_score(scorer):
    token_ids = [50277, 17, 1227, 740] * 120
    score = scorer.calculate_nll(token_ids)
    assert score >= 0
