import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


class HDFSAnomalyScorer:
    def __init__(
        self,
        model_name="honicky/pythia-14m-hdfs-logs",
        threshold_path="artifacts/experiments/threshold.json",
        max_length=405,
        device=None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        with open(Path(threshold_path), "r") as file:
            self.threshold = float(json.load(file)["threshold"])

        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def calculate_nll(self, token_ids: list[int]) -> float:
        if len(token_ids) < 2:
            raise ValueError("At least two tokens are required.")

        total_loss = 0.0
        total_tokens = 0
        start = 0

        while start < len(token_ids) - 1:
            end = min(start + self.max_length, len(token_ids))
            chunk = token_ids[start:end]
            input_ids = torch.tensor(
                [chunk], dtype=torch.long, device=self.device
            )

            with torch.inference_mode():
                logits = self.model(input_ids=input_ids).logits
                shift_logits = logits[:, :-1, :].float()
                shift_labels = input_ids[:, 1:]
                loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                    reduction="sum",
                )

            total_loss += loss.item()
            total_tokens += shift_labels.numel()

            if end == len(token_ids):
                break
            start = end - 1

        return total_loss / total_tokens

    def predict(self, token_ids: list[int]) -> dict:
        score = self.calculate_nll(token_ids)
        return {
            "anomaly_score": score,
            "threshold": self.threshold,
            "prediction": "Anomaly" if score >= self.threshold else "Normal",
        }
