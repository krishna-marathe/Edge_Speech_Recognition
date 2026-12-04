"""Integration test for PyTorchWhisperEngine using local FP32 model and data/sample.wav."""

from pathlib import Path
import pytest

from src.asr_engine import PyTorchWhisperEngine


@pytest.mark.integration
def test_whisper_fp32_cpu_sample_wav():
    model_dir = Path("models/whisper-tiny-en-fp32")
    sample_wav = Path("data/sample.wav")
    if not model_dir.is_dir() or not sample_wav.is_file():
        pytest.skip("Local FP32 model or data/sample.wav not present.")

    engine = PyTorchWhisperEngine(model_dir=model_dir, device="cpu", cpu_threads=4)
    load_s = engine.load()
    assert load_s > 0

    res = engine.transcribe(sample_wav)
    assert res.audio_duration_s == pytest.approx(4.872, abs=0.05)
    assert res.inference_latency_s > 0
    assert res.end_to_end_latency_s >= res.inference_latency_s
    assert len(res.raw_text) > 0
    assert res.precision == "fp32"
