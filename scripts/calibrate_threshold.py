
import json
import time
import numpy as np
import torch

from datasets import load_dataset
from transformers import AutoModelForCausalLM
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

MODEL_NAME = "honicky/pythia-14m-hdfs-logs"
MAX_LENGTH = 405
BATCH_SIZE = 8

def score_dataset(model, dataset):
    """Calculate mean token NLL for every block using batched windows."""

    scores_sum = np.zeros(len(dataset), dtype=np.float64)
    token_counts = np.zeros(len(dataset), dtype=np.int64)

    # Build windows while retaining their source block index.
    windows = []

    for index, sample in enumerate(dataset):
        tokens = sample["tokenized_block"]
        start = 0

        while start < len(tokens) - 1:
            end = min(start + MAX_LENGTH, len(tokens))
            chunk = tokens[start:end]

            if len(chunk) >= 2:
                windows.append((index, chunk))

            if end == len(tokens):
                break

            start = end - 1

    print(f"Total inference windows: {len(windows)}")

    pad_id = 0
    model.eval()

    for batch_start in range(0, len(windows), BATCH_SIZE):
        batch = windows[batch_start:batch_start + BATCH_SIZE]
        max_len = max(len(chunk) for _, chunk in batch)

        input_ids = torch.full(
            (len(batch), max_len),
            pad_id,
            dtype=torch.long
        )
        attention_mask = torch.zeros(
            (len(batch), max_len),
            dtype=torch.long
        )

        for row, (_, chunk) in enumerate(batch):
            input_ids[row, :len(chunk)] = torch.tensor(chunk)
            attention_mask[row, :len(chunk)] = 1

        with torch.no_grad():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            ).logits

        # Next-token prediction loss, excluding padding.
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        valid_mask = attention_mask[:, 1:].bool()

        token_losses = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none"
        ).reshape(len(batch), -1)

        token_losses = token_losses * valid_mask
        batch_sums = token_losses.sum(dim=1).cpu().numpy()
        batch_counts = valid_mask.sum(dim=1).cpu().numpy()

        for row, (sample_index, _) in enumerate(batch):
            scores_sum[sample_index] += batch_sums[row]
            token_counts[sample_index] += batch_counts[row]

        completed = min(batch_start + BATCH_SIZE, len(windows))
        if completed % 400 < BATCH_SIZE:
            print(f"Processed {completed}/{len(windows)} windows")

    return scores_sum / np.maximum(token_counts, 1)


def main():
    started = time.time()

    print("Loading validation split...")
    dataset = load_dataset(
        "honicky/hdfs-logs-encoded-blocks",
        split="validation"
    )

    labels = np.array([
        1 if label == "Anomaly" else 0
        for label in dataset["label"]
    ])

    print("Loading pretrained model...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.to("cpu")
    model.eval()

    print("Scoring validation blocks...")
    scores = score_dataset(model, dataset)

    print("\nCalculating metrics...")
    precision, recall, thresholds = precision_recall_curve(
        labels, scores
    )

    # Last precision/recall point has no corresponding threshold.
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    predictions = (scores >= best_threshold).astype(int)

    print("\n========== VALIDATION RESULTS ==========")
    print("ROC-AUC:", round(roc_auc_score(labels, scores), 4))
    print("PR-AUC:", round(average_precision_score(labels, scores), 4))
    print("Best threshold:", round(best_threshold, 6))
    print("Best F1:", round(f1_values[best_index], 4))

    print("\nClassification report:")
    print(classification_report(
        labels,
        predictions,
        target_names=["Normal", "Anomaly"],
        digits=4
    ))

    print("Confusion matrix:")
    print(confusion_matrix(labels, predictions))

    calibration = {
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "threshold": best_threshold,
        "validation_roc_auc": float(roc_auc_score(labels, scores)),
        "validation_pr_auc": float(average_precision_score(labels, scores)),
        "validation_f1": float(f1_values[best_index]),
        "threshold_selection": "maximum_validation_f1",
    }

    with open("threshold.json", "w") as file:
        json.dump(calibration, file, indent=4)

    print("\nSaved threshold to threshold.json")
    print("Elapsed time:", round(time.time() - started, 2), "seconds")


if __name__ == "__main__":
    main()
