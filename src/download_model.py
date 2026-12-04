
from pathlib import Path

import torch
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
)

MODEL_ID = "openai/whisper-tiny.en"
MODEL_DIR = Path("models/whisper-tiny-en-fp32")

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {device}")
print(f"Downloading model: {MODEL_ID}")

processor = WhisperProcessor.from_pretrained(MODEL_ID)

model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_ID
).float()

model.eval()

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model.save_pretrained(MODEL_DIR)
processor.save_pretrained(MODEL_DIR)

total_params = sum(p.numel() for p in model.parameters())
weight_bytes = sum(
    p.numel() * p.element_size()
    for p in model.parameters()
)

model = model.to(device)

print("\nModel downloaded successfully!")
print(f"Saved to: {MODEL_DIR}")
print(f"Parameters: {total_params:,}")
print(f"Weight size: {weight_bytes / 1e6:.2f} MB")
print(f"Precision: {next(model.parameters()).dtype}")
print(f"Model device: {next(model.parameters()).device}")
