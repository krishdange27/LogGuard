import json
import subprocess
from pathlib import Path

import mlflow

EXPERIMENT_NAME = "LogGuard-HDFS-Anomaly-Detection"


def read_json(path):
    with open(path) as file:
        return json.load(file)


def get_git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True
        ).strip()
    except subprocess.CalledProcessError:
        return "unknown"


def main():
    threshold_data = read_json("reports/threshold.json")
    test_metrics = read_json("reports/metrics.json")

    manifest = read_json("artifacts/experiments/model_manifest.json")

    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="LogGuard-Initial-Evaluation"):

        mlflow.log_params({
            "model_name": manifest["model_name"],
            "dataset_name": manifest["dataset_name"],
            "max_sequence_length": manifest["max_sequence_length"],
            "window_overlap": manifest["window_overlap"],
            "scoring_method": manifest["scoring_method"],
            "threshold_selection": manifest["threshold_selection"],
            "git_commit": get_git_sha(),
            "dvc_pipeline": "prepare-calibrate-evaluate",
        })

        metrics = {
            "validation_roc_auc": threshold_data["validation_roc_auc"],
            "validation_pr_auc": threshold_data["validation_pr_auc"],
            "validation_f1": threshold_data["validation_f1"],
            "test_roc_auc": test_metrics["test_roc_auc"],
            "test_pr_auc": test_metrics["test_pr_auc"],
            "test_precision": test_metrics["test_precision"],
            "test_recall": test_metrics["test_recall"],
            "test_f1": test_metrics["test_f1"],
        }

        mlflow.log_metrics(metrics)
        mlflow.log_metric(
            "decision_threshold",
            threshold_data["threshold"]
        )

        for path in [
            "reports/threshold.json",
            "reports/metrics.json",
            "reports/calibration_metrics.json",
            "artifacts/experiments/model_manifest.json",
        ]:
            mlflow.log_artifact(path)

        print("MLflow run logged successfully.")
        print("Run ID:", mlflow.active_run().info.run_id if mlflow.active_run() else "Completed")


if __name__ == "__main__":
    main()
