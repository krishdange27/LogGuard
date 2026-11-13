import pytest
from src.scorer import HDFSAnomalyScorer


@pytest.fixture(scope="module")
def scorer():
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
