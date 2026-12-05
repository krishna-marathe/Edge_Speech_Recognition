"""Unit and integration tests for Phase 6 node mapping, hybrid sensitivity, and selective precision."""

from pathlib import Path
import pytest
import yaml

from eval.analyze_generation_errors import detect_repetition
from quant.analyze_sensitivity import map_onnx_graph_nodes


def test_selective_precision_config_loads():
    cfg_path = Path("configs/selective_precision.yaml")
    assert cfg_path.is_file()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["targets"]["max_deployment_mb"] == 60.0
    assert cfg["targets"]["max_wer_increase_pp"] == 1.0
    assert cfg["architecture"]["encoder_layers"] == 4
    assert cfg["architecture"]["decoder_layers"] == 4


def test_repetition_detector():
    assert detect_repetition("hello world this is normal speech") is False
    assert detect_repetition("in the past in the past in the past in the past") is True


def test_node_mapping_on_local_fp32_onnx_if_present():
    enc = Path("models/whisper-tiny-en-onnx-fp32/encoder_model.onnx")
    if not enc.is_file():
        pytest.skip("Unmerged FP32 ONNX not present.")
    mapping = map_onnx_graph_nodes(enc, "encoder")
    assert mapping["group_counts"]["conv_frontend"] == 2
    assert mapping["group_counts"]["ffn"] == 8
    assert mapping["group_counts"]["self_attn_proj"] == 16
    assert mapping["group_counts"]["self_attn_act_matmul"] == 8


@pytest.mark.integration
def test_selective_dynenc_statdec_sample_wav():
    from src.onnx_asr_engine import ONNXWhisperEngine

    mdir = Path("models/whisper-tiny-en-onnx-selective-dynenc-statdec")
    sample_wav = Path("data/sample.wav")
    if not mdir.is_dir() or not sample_wav.is_file():
        pytest.skip("Selective model or sample.wav not present.")
    engine = ONNXWhisperEngine(model_dir=mdir, cpu_threads=4, allow_spinning=False)
    engine.load()
    res = engine.transcribe(sample_wav)
    assert "artificial intelligence" in res.raw_text.lower()
