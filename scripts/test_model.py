
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "honicky/pythia-14m-hdfs-logs"

print("Downloading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Downloading pretrained model...")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model.eval()
model.to("cpu")

print("\nModel loaded successfully!")
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Tokenizer vocabulary:", len(tokenizer))

# Temporary smoke-test input.
# We will replace this with correctly encoded HDFS sequences.
sample = "Block received from DataNode <|sep|> Block replicated successfully"

inputs = tokenizer(
    sample,
    return_tensors="pt",
    truncation=True,
    max_length=405
)

with torch.no_grad():
    outputs = model(**inputs, labels=inputs["input_ids"])

loss = outputs.loss
perplexity = torch.exp(loss)

print("\nInference successful!")
print("Input tokens:", inputs["input_ids"].shape[1])
print("Loss:", loss.item())
print("Perplexity:", perplexity.item())
