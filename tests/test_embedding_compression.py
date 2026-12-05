"""Unit and integration tests for Phase 6E embedding compression (FP16, INT8, packed INT4)."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest

from quant.embedding_compression import (
    compress_decoder_embedding,
    dequantize_embedding_int4_packed,
    quantize_embedding_int4_packed_per_row,
    quantize_embedding_int8_per_row,
)


def test_int8_and_int4_embedding_quantization_accuracy():
    rng = np.random.RandomState(42)
    w = rng.randn(32, 16).astype(np.float32) * 0.05

    q8, s8 = quantize_embedding_int8_per_row(w)
    assert q8.dtype == np.int8
    recon8 = q8.astype(np.float32) * s8
    assert np.sqrt(np.mean((w - recon8) ** 2)) < 1e-3

    pk4, s4 = quantize_embedding_int4_packed_per_row(w)
    assert pk4.dtype == np.uint8
    assert pk4.shape == (32, 8)
    recon4 = dequantize_embedding_int4_packed(pk4, s4)
    assert np.sqrt(np.mean((w - recon4) ** 2)) < 0.02


def test_compress_decoder_embedding_synthetic_graph(tmp_path: Path):
    w = np.random.RandomState(0).randn(16, 8).astype(np.float32) * 0.1
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "t"])
    out = helper.make_tensor_value_info("emb_out", TensorProto.FLOAT, ["b", "t", 8])
    w_init = numpy_helper.from_array(w, name="model.decoder.embed_tokens.weight")
    node = helper.make_node("Gather", inputs=["model.decoder.embed_tokens.weight", "input_ids"], outputs=["emb_out"], axis=0)
    graph = helper.make_graph([node], "emb_test", [ids], [out], initializer=[w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8

    src = tmp_path / "src.onnx"
    onnx.save(model, str(src))

    test_ids = np.array([[1, 5, 12]], dtype=np.int64)
    expected = w[test_ids]

    for mode, tol in [("fp16", 1e-3), ("int8", 2e-3), ("int4", 3e-2)]:
        dst = tmp_path / f"dst_{mode}.onnx"
        rep = compress_decoder_embedding(src, dst, mode)
        assert rep["rewritten_gather_nodes"] == 1
        sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
        actual = sess.run(None, {"input_ids": test_ids})[0]
        assert actual.shape == expected.shape
        assert actual.dtype == np.float32
        assert np.max(np.abs(actual - expected)) < tol


@pytest.mark.integration
@pytest.mark.parametrize(
    "model_dir_str",
    [
        "models/whisper-tiny-en-onnx-int8-perchannel-embed-fp16",
        "models/whisper-tiny-en-onnx-int8-perchannel-embed-int8",
        "models/whisper-tiny-en-onnx-int8-perchannel-embed-int4",
    ],
)
def test_compressed_embedding_models_transcribe_sample_wav(model_dir_str: str):
    from src.onnx_asr_engine import ONNXWhisperEngine

    mdir = Path(model_dir_str)
    sample_wav = Path("data/sample.wav")
    if not mdir.is_dir() or not sample_wav.is_file():
        pytest.skip(f"Missing {mdir} or {sample_wav}")
    engine = ONNXWhisperEngine(model_dir=mdir, cpu_threads=4, allow_spinning=False)
    engine.load()
    res = engine.transcribe(sample_wav)
    assert "artificial intelligence" in res.raw_text.lower()
