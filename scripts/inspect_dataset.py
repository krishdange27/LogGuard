
from datasets import load_dataset
from collections import Counter
import numpy as np

DATASET_NAME = "honicky/hdfs-logs-encoded-blocks"

for split in ["train", "validation", "test"]:
    print(f"\n{'=' * 45}")
    print(f" SPLIT: {split.upper()}")
    print(f"{'=' * 45}")

    dataset = load_dataset(DATASET_NAME, split=split)

    labels = Counter(dataset["label"])
    lengths = [len(x) for x in dataset["tokenized_block"]]

    print("Total samples:", len(dataset))
    print("Label distribution:", dict(labels))
    print("Average token length:", round(np.mean(lengths), 2))
    print("Minimum token length:", min(lengths))
    print("Maximum token length:", max(lengths))

    print("\nOne sample from each available label:")
    seen = set()

    for sample in dataset:
        if sample["label"] not in seen:
            print("Label:", sample["label"])
            print("Block ID:", sample["block_id"])
            print("Events:", sample["event_encoded"][:250])
            print("Token count:", len(sample["tokenized_block"]))
            seen.add(sample["label"])

        if len(seen) == len(labels):
            break

