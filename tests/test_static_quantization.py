"""Unit and integration tests for Phase 4 static INT8 QDQ quantization."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import yaml

from quant.calibration_reader import NPZCalibrationDataReader
from quant.static_int8 import inspect_qdq_coverage
from src.onnx_asr_engine import ONNXWhisperEngine


def test_static_quantization_config_loads():
    cfg_path = Path("configs/static_quantization.yaml")
    assert cfg_path.is_file()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["static_quantization"]

    assert cfg["quant_format"] == "QDQ"
    assert cfg["weight_type"] == "QInt8"
    assert cfg["per_channel"] is True
    assert cfg["sample_counts"] == [50, 100, 200, 500]


def test_qdq_coverage_detection_on_synthetic_graph(tmp_path: Path):
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    # Build a small MatMul graph
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    w = helper.make_tensor("w", TensorProto.FLOAT, [4, 4], np.eye(4, dtype=np.float32).flatten().tolist())
    node = helper.make_node("MatMul", inputs=["x", "w"], outputs=["y"])
    graph = helper.make_graph([node], "mm_qdq", [x], [y], initializer=[w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8

    in_path = tmp_path / "in.onnx"
    out_path = tmp_path / "out.onnx"
    onnx.save(model, str(in_path))

    rec = tmp_path / "r0.npz"
    np.savez(rec, x=np.ones((1, 4), dtype=np.float32))
    reader = NPZCalibrationDataReader([rec], expected_input_names=["x"])

    quantize_static(
        model_input=str(in_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["MatMul"],
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    cov = inspect_qdq_coverage(out_path)
    assert cov["quantized_initializer_count"] >= 1
    assert cov["qdq_operator_counts"].get("QuantizeLinear", 0) >= 1
    assert cov["qdq_operator_counts"].get("DequantizeLinear", 0) >= 1
    assert cov["int8_weight_byte_coverage_pct"] == 100.0


@pytest.mark.integration
def test_static_int8_sample_wav_inference():
    candidates = [
        Path("models/whisper-tiny-en-onnx-static-minmax_100"),
        Path("models/whisper-tiny-en-onnx-static-percentile_100"),
        Path("models/whisper-tiny-en-onnx-static-pilot10_uint8"),
    ]
    model_dir = next((p for p in candidates if p.is_dir()), None)
    sample_wav = Path("data/sample.wav")
    if model_dir is None or not sample_wav.is_file():
        pytest.skip("Static INT8 model or data/sample.wav not present.")

    engine = ONNXWhisperEngine(model_dir=model_dir, cpu_threads=4, allow_spinning=False)
    engine.load()
    res = engine.transcribe(sample_wav)
    assert len(res.raw_text) > 0
    assert res.inference_latency_s > 0
