
import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "honicky/pythia-14m-hdfs-logs"
MAX_LENGTH = 405
SAMPLES_PER_CLASS = 50

print("Loading validation data...")
dataset = load_dataset(
    "honicky/hdfs-logs-encoded-blocks",
    split="validation"
)

normal_indices = []
anomaly_indices = []

for i, label in enumerate(dataset["label"]):
    if label == "Normal" and len(normal_indices) < SAMPLES_PER_CLASS:
        normal_indices.append(i)
    elif label == "Anomaly" and len(anomaly_indices) < SAMPLES_PER_CLASS:
        anomaly_indices.append(i)

indices = normal_indices + anomaly_indices
samples = dataset.select(indices)

print("Normal samples:", len(normal_indices))
print("Anomaly samples:", len(anomaly_indices))

print("\nLoading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()
model.to("cpu")

def calculate_score(token_ids):
    """Calculate mean token-level NLL using 405-token windows."""
    token_ids = list(token_ids)
    losses = []

    # Each window carries one preceding token as context.
    start = 0

    while start < len(token_ids) - 1:
        end = min(start + MAX_LENGTH, len(token_ids))
        chunk = token_ids[start:end]

        input_ids = torch.tensor([chunk], dtype=torch.long)
        labels = input_ids.clone()

        # Ignore the first token of each window as a target.
        if start > 0:
            labels[0, 0] = -100

        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=labels)

        # Recover summed token loss from mean loss.
        valid_tokens = (labels[:, 1:] != -100).sum().item()
        losses.append((outputs.loss.item(), valid_tokens))

        if end == len(token_ids):
            break

        start = end - 1

    total_loss = sum(loss * count for loss, count in losses)
    total_tokens = sum(count for _, count in losses)

    return total_loss / total_tokens if total_tokens else 0.0


print("\nScoring samples...")
results = []

for i, sample in enumerate(samples):
    score = calculate_score(sample["tokenized_block"])

    results.append({
        "label": sample["label"],
        "block_id": sample["block_id"],
        "nll": score,
        "perplexity": float(np.exp(min(score, 50)))
    })

    if (i + 1) % 10 == 0:
        print(f"Scored {i + 1}/{len(samples)}")

normal_scores = [
    r["nll"] for r in results if r["label"] == "Normal"
]
anomaly_scores = [
    r["nll"] for r in results if r["label"] == "Anomaly"
]

print("\n========== RESULTS ==========")
print("Normal mean NLL:", np.mean(normal_scores))
print("Anomaly mean NLL:", np.mean(anomaly_scores))
print("Normal median NLL:", np.median(normal_scores))
print("Anomaly median NLL:", np.median(anomaly_scores))

print("\nFirst 10 scored samples:")
for result in results[:10]:
    print(result)
