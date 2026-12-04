"""Integration tests for ONNXWhisperEngine and PyTorch vs ONNX parity."""

from pathlib import Path
import pytest

from eval.metrics import build_english_normalizer, normalize_text
from src.asr_engine import PyTorchWhisperEngine
from src.onnx_asr_engine import ONNXWhisperEngine


@pytest.mark.integration
def test_onnx_session_load_and_parity_sample_wav():
    pt_dir = Path("models/whisper-tiny-en-fp32")
    onnx_dir = Path("models/whisper-tiny-en-onnx-fp32")
    sample_wav = Path("data/sample.wav")
    if not pt_dir.is_dir() or not onnx_dir.is_dir() or not sample_wav.is_file():
        pytest.skip("Local PyTorch/ONNX models or data/sample.wav not present.")

    onnx_engine = ONNXWhisperEngine(model_dir=onnx_dir, cpu_threads=4)
    load_s = onnx_engine.load()
    assert load_s > 0
    meta = onnx_engine.get_metadata()
    assert meta["backend"] == "onnxruntime"
    assert "CPUExecutionProvider" in meta["session_providers"]["encoder"]

    onnx_res = onnx_engine.transcribe(sample_wav)
    assert onnx_res.inference_latency_s > 0
    assert onnx_res.end_to_end_latency_s >= onnx_res.inference_latency_s

    pt_engine = PyTorchWhisperEngine(model_dir=pt_dir, device="cpu", cpu_threads=4)
    pt_engine.load()
    pt_res = pt_engine.transcribe(sample_wav)

    norm = build_english_normalizer(pt_dir / "normalizer.json")
    assert normalize_text(onnx_res.raw_text, norm) == normalize_text(pt_res.raw_text, norm)
