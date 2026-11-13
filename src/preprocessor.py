from transformers import AutoTokenizer


class HDFSPreprocessor:
    def __init__(self, model_name="honicky/pythia-14m-hdfs-logs"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def encode(self, event_sequence: str) -> list[int]:
        if not event_sequence or not event_sequence.strip():
            raise ValueError("Event sequence cannot be empty.")

        token_ids = self.tokenizer(
            event_sequence,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]

        if len(token_ids) < 2:
            raise ValueError("At least two tokens are required.")

        return token_ids
