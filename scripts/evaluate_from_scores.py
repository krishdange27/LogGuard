import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.experiment_config import load_config


def main():
    config = load_config()

    df = pd.read_csv("artifacts/experiments/test_scores.csv")

    with open("reports/threshold.json") as f:
        calibration = json.load(f)

    threshold = calibration["threshold"]

    labels = (df["label"] == "Anomaly").astype(int).to_numpy()
    scores = df["nll"].to_numpy()
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    result = {
        "model_name": config["model_name"],
        "threshold": threshold,
        "test_samples": len(df),
        "test_roc_auc": float(roc_auc_score(labels, scores)),
        "test_pr_auc": float(average_precision_score(labels, scores)),
        "test_precision": float(precision_score(labels, predictions, zero_division=0)),
        "test_recall": float(recall_score(labels, predictions, zero_division=0)),
        "test_f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": {
            "true_normal": int(tn),
            "false_anomaly": int(fp),
            "missed_anomaly": int(fn),
            "detected_anomaly": int(tp),
        },
    }

    Path("reports").mkdir(exist_ok=True)

    with open("reports/metrics.json", "w") as f:
        json.dump(result, f, indent=4)

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
