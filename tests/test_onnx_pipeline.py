"""Unit tests for Phase 2 ONNX export config, inspection, comparison, and interface parity."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import yaml

from eval.compare_backends import build_comparison
from eval.metrics import compute_artifact_sizes
from export.inspect_onnx import inspect_onnx_directory, inspect_single_onnx
from export.validate_onnx import compute_array_diff_stats
from src.asr_engine import ASREngine, PyTorchWhisperEngine
from src.onnx_asr_engine import ONNXWhisperEngine


def test_onnx_export_config_loads():
    cfg_path = Path("configs/onnx_export.yaml")
    assert cfg_path.is_file()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["export"]

    assert cfg["task"] == "automatic-speech-recognition-with-past"
    assert cfg["dtype"] == "fp32"
    assert cfg["device"] == "cpu"
    assert cfg["no_post_process"] is True
    assert cfg["optimize"] is None


def test_backend_interface_compatibility():
    assert issubclass(PyTorchWhisperEngine, ASREngine)
    assert issubclass(ONNXWhisperEngine, ASREngine)


def test_numerical_comparison_utilities():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = np.array([[1.0, 2.001], [3.0, 4.0]], dtype=np.float32)
    stats = compute_array_diff_stats(a, b)
    assert stats["max_abs_diff"] == pytest.approx(0.001, abs=1e-6)
    assert stats["mean_abs_diff"] == pytest.approx(0.00025, abs=1e-6)
    assert stats["rel_l2_error"] > 0.0

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_array_diff_stats(a, np.zeros((2, 3), dtype=np.float32))


def test_synthetic_onnx_inspection_and_size_accounting(tmp_path: Path):
    # Build a minimal valid ONNX graph (Add) in tmp_path
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [1, 4], [1.0, 2.0, 3.0, 4.0])
    node = helper.make_node("Add", inputs=["x", "bias"], outputs=["y"])
    graph = helper.make_graph([node], "tiny_add", [x], [y], initializer=[bias])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8

    onnx_path = tmp_path / "tiny.onnx"
    onnx.save(model, str(onnx_path))
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")

    info = inspect_single_onnx(onnx_path)
    assert info["file_name"] == "tiny.onnx"
    assert info["ir_version"] == 8
    assert info["onnx_checker_passed"] is True
    assert info["ort_session_init_passed"] is True
    assert info["operator_counts"]["Add"] == 1
    assert info["initializer_count"] == 1

    dir_report = inspect_onnx_directory(tmp_path)
    assert dir_report["onnx_graph_count"] == 1
    assert dir_report["complete_deployment_bytes"] > info["file_size_bytes"]

    sizes = compute_artifact_sizes(tmp_path)
    assert sizes["weight_file_bytes"] == onnx_path.stat().st_size
    assert sizes["total_artifact_bytes"] == dir_report["complete_deployment_bytes"]


def test_comparison_schema_consistency():
    dummy_acc = {
        "experiment_id": "exp",
        "accuracy": {
            "wer_percent": 6.0,
            "substitutions": 1,
            "deletions": 0,
            "insertions": 0,
            "aggregate_inference_rtf": 0.2,
            "aggregate_end_to_end_rtf": 0.21,
            "inference_latency_stats": {"median_s": 1.0},
            "end_to_end_latency_stats": {"median_s": 1.05},
        },
        "memory": {"rss_sampled_peak_mb": 900.0},
        "model_load_time_s": 0.8,
        "model_artifact_sizes": {"total_artifact_mb": 156.0},
    }
    dummy_perf = {
        "experiment_id": "perf",
        "performance": {
            "aggregate_inference_rtf": 0.2,
            "aggregate_end_to_end_rtf": 0.21,
            "inference_latency_stats": {"median_s": 1.0, "p95_s": 1.5},
            "end_to_end_latency_stats": {"median_s": 1.05},
        },
        "memory": {"rss_sampled_peak_mb": 900.0},
    }
    comp = build_comparison(dummy_acc, dummy_acc, dummy_perf, dummy_perf)
    assert comp["wer_diff_pp"] == 0.0
    assert comp["wer_within_threshold"] is True
