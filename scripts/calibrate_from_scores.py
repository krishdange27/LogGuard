import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    f1_score,
)

from src.experiment_config import load_config


def main():
    config = load_config()
    df = pd.read_csv("artifacts/experiments/validation_scores.csv")

    labels = (df["label"] == "Anomaly").astype(int).to_numpy()
    scores = df["nll"].to_numpy()

    precision, recall, thresholds = precision_recall_curve(labels, scores)

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))
    threshold = float(thresholds[best_index])
    predictions = (scores >= threshold).astype(int)

    result = {
        "model_name": config["model_name"],
        "threshold": threshold,
        "threshold_selection": "maximum_validation_f1",
        "validation_roc_auc": float(roc_auc_score(labels, scores)),
        "validation_pr_auc": float(average_precision_score(labels, scores)),
        "validation_f1": float(f1_score(labels, predictions)),
        "validation_samples": len(df),
    }

    Path("reports").mkdir(exist_ok=True)

    with open("reports/threshold.json", "w") as f:
        json.dump(result, f, indent=4)

    with open("reports/calibration_metrics.json", "w") as f:
        json.dump({
            "validation_roc_auc": result["validation_roc_auc"],
            "validation_pr_auc": result["validation_pr_auc"],
            "validation_f1": result["validation_f1"],
        }, f, indent=4)

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
