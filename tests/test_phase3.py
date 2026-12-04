"""Unit and integration tests for Phase 3 weight analysis, FP16, and Dynamic INT8."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import yaml

from export.analyze_weights import analyze_onnx_directory
from quant.dynamic_int8 import inspect_quantization_coverage, quantize_directory_dynamic_int8
from src.onnx_asr_engine import ONNXWhisperEngine


def _build_matmul_graph(path: Path, weight_vals: np.ndarray) -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    w = helper.make_tensor("w", TensorProto.FLOAT, list(weight_vals.shape), weight_vals.flatten().tolist())
    node = helper.make_node("MatMul", inputs=["x", "w"], outputs=["y"])
    graph = helper.make_graph([node], "mm_graph", [x], [y], initializer=[w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_quantization_config_loads():
    cfg_path = Path("configs/quantization.yaml")
    assert cfg_path.is_file()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["phase3"]["cpu_threads_sweep"] == [1, 2, 4]
    assert cfg["dynamic_int8"]["weight_type"] == "QInt8"
    assert "MatMul" in cfg["dynamic_int8"]["op_types_to_quantize"]


def test_duplicate_initializer_detection(tmp_path: Path):
    w = np.arange(16, dtype=np.float32).reshape(4, 4)
    _build_matmul_graph(tmp_path / "a.onnx", w)
    _build_matmul_graph(tmp_path / "b.onnx", w)

    report = analyze_onnx_directory(tmp_path)
    assert report["summary"]["total_initializer_count"] == 2
    assert report["summary"]["unique_initializer_count"] == 1
    assert report["summary"]["duplicated_initializer_bytes"] == 64


def test_dynamic_int8_coverage_and_nested_inspection(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    w = np.random.RandomState(42).randn(4, 4).astype(np.float32)
    _build_matmul_graph(src / "encoder_model.onnx", w)
    (src / "tokenizer.json").write_text("{}", encoding="utf-8")

    rep = quantize_directory_dynamic_int8(
        source_dir=src,
        output_dir=dst,
        per_channel=True,
        op_types_to_quantize=["MatMul"],
        extra_options={"WeightSymmetric": True},
        attempt_merge=False,
    )
    cov = rep["coverage_per_graph"][0]
    assert cov["quantized_initializer_count"] >= 1
    assert cov["int8_operator_counts"].get("MatMulInteger", 0) == 1
    assert cov["int8_weight_byte_coverage_pct"] == 100.0


@pytest.mark.integration
@pytest.mark.parametrize(
    "model_dir_str",
    [
        "models/whisper-tiny-en-onnx-fp32-compact",
        "models/whisper-tiny-en-onnx-fp16",
        "models/whisper-tiny-en-onnx-int8-pertensor",
        "models/whisper-tiny-en-onnx-int8-perchannel",
    ],
)
def test_phase3_model_variants_transcribe_sample_wav(model_dir_str: str):
    mdir = Path(model_dir_str)
    sample_wav = Path("data/sample.wav")
    if not mdir.is_dir() or not sample_wav.is_file():
        pytest.skip(f"Missing {mdir} or {sample_wav}")

    engine = ONNXWhisperEngine(model_dir=mdir, cpu_threads=4, allow_spinning=False)
    engine.load()
    res = engine.transcribe(sample_wav)
    assert "artificial intelligence" in res.raw_text.lower()
    assert res.inference_latency_s > 0
