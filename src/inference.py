
from pathlib import Path
import time

import torch
import librosa

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
)

# Configuration
MODEL_DIR = Path("models/whisper-tiny-en-fp32")
AUDIO_PATH = Path("data/sample.wav")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")

# 1. Load locally saved model
print("Loading model...")

processor = WhisperProcessor.from_pretrained(MODEL_DIR)

model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_DIR
).float().to(DEVICE)

model.eval()

# 2. Load and preprocess audio
print("Loading audio...")

audio, sample_rate = librosa.load(
    AUDIO_PATH,
    sr=16000,
    mono=True
)

audio_duration = len(audio) / sample_rate

if audio_duration == 0 or audio_duration > 30:
    raise ValueError("Use an audio clip between 0 and 30 seconds.")

inputs = processor(
    audio,
    sampling_rate=sample_rate,
    return_tensors="pt",
    return_attention_mask=True
)

inputs = {
    key: value.to(DEVICE)
    for key, value in inputs.items()
}

# 3. Perform inference
print("Performing speech recognition...")

if DEVICE == "cuda":
    torch.cuda.synchronize()

start_time = time.perf_counter()

with torch.inference_mode():
    predicted_ids = model.generate(
        **inputs,
        do_sample=False
    )

if DEVICE == "cuda":
    torch.cuda.synchronize()

latency = time.perf_counter() - start_time

# 4. Decode predicted tokens
transcription = processor.batch_decode(
    predicted_ids,
    skip_special_tokens=True
)[0].strip()

# 5. Calculate real-time factor
rtf = latency / audio_duration

# 6. Display results
print("\n" + "=" * 50)
print("FP32 WHISPER INFERENCE RESULTS")
print("=" * 50)

print(f"Transcription: {transcription}")
print(f"Audio duration: {audio_duration:.3f} seconds")
print(f"Inference latency: {latency:.3f} seconds")
print(f"Real-time factor: {rtf:.4f}")
print(f"Precision: {next(model.parameters()).dtype}")
print(f"Device: {DEVICE}")

print("=" * 50)
