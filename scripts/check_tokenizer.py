from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_NAME = "honicky/pythia-14m-hdfs-logs"
DATASET_NAME = "honicky/hdfs-logs-encoded-blocks"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
dataset = load_dataset(DATASET_NAME, split="validation[:5]")

for index, sample in enumerate(dataset):
    generated = tokenizer(
        sample["event_encoded"],
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]
    expected = sample["tokenized_block"]
    print(
        f"Sample {index}:",
        "MATCH" if generated == expected else "MISMATCH",
        f"(generated={len(generated)}, dataset={len(expected)})",
    )
