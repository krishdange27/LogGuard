
from datasets import load_dataset
from src.scorer import HDFSAnomalyScorer

print("Initializing LogGuard scorer...")

scorer = HDFSAnomalyScorer()

print("\nLoading one validation sample...")

dataset = load_dataset(
    "honicky/hdfs-logs-encoded-blocks",
    split="validation[:5]"
)

for sample in dataset:
    result = scorer.predict(sample["tokenized_block"])

    print("\nBlock ID:", sample["block_id"])
    print("Actual label:", sample["label"])
    print("Predicted:", result["prediction"])
    print("Anomaly score:", round(result["anomaly_score"], 6))
    print("Threshold:", result["threshold"])
