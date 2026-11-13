import json
from pathlib import Path

import pandas as pd

FILES = {
    "validation": "artifacts/experiments/validation_scores.csv",
    "test": "artifacts/experiments/test_scores.csv",
}

REQUIRED_COLUMNS = {"block_id", "label", "nll", "perplexity"}
VALID_LABELS = {"Normal", "Anomaly"}


def main():
    report = {}

    for split, filename in FILES.items():
        df = pd.read_csv(filename)

        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"{split}: missing columns {missing}")

        if df.empty or df.isnull().any().any():
            raise ValueError(f"{split}: empty data or missing values")

        if not set(df["label"].unique()).issubset(VALID_LABELS):
            raise ValueError(f"{split}: unexpected labels")

        if not (df["nll"].map(lambda x: pd.notna(x) and abs(x) != float("inf"))).all():
            raise ValueError(f"{split}: invalid NLL scores")

        report[split] = {
            "samples": len(df),
            "normal": int((df["label"] == "Normal").sum()),
            "anomaly": int((df["label"] == "Anomaly").sum()),
        }

    Path("reports").mkdir(exist_ok=True)

    with open("reports/data_validation.json", "w") as f:
        json.dump(report, f, indent=4)

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
