# Phase 3C: Dynamic INT8 Quantization

## 1. Quantization Strategy (`quant/dynamic_int8.py`)

- **API**: `onnxruntime.quantization.quantize_dynamic` (`QuantType.QInt8`, `WeightSymmetric=True`, `op_types_to_quantize=["MatMul", "Gemm"]`).
- **Excluded Operations**: `Conv`, `Softmax`, `LayerNormalization`, embeddings (`Gather`), and KV-cache tensors remain in FP32.
- **Nested `If` Subgraph Finding (Critical)**:
  - Running `quantize_dynamic` directly on `decoder_model_merged.onnx` resulted in **`0.0%` quantization coverage (`0` INT8 bytes, `0` `MatMulInteger` ops)** because ORT's `quantize_dynamic` skipped `MatMul` nodes inside `If` (`then_branch` / `else_branch`) subgraphs.
  - **Working Workflow**: Quantize the separate graphs (`encoder_model.onnx`, `decoder_model.onnx`, `decoder_with_past_model.onnx`) first, then merge the quantized decoders via `optimum.onnx.graph_transformations.merge_decoders(..., strict=False)` into `decoder_model_merged.onnx`.

## 2. Quantization Coverage & Storage

Both `per-tensor` (`models/whisper-tiny-en-onnx-int8-pertensor/`) and `per-channel` (`models/whisper-tiny-en-onnx-int8-perchannel/`) merged cleanly:

| Variant | Complete Size | `encoder_model.onnx` INT8 Coverage | `decoder_model_merged.onnx` INT8 Coverage | INT8 Ops |
| :--- | ---: | :--- | :--- | :--- |
| **Dynamic INT8 Per-Tensor** | `127.34 MB` | `7.08 MB` INT8 / `4.52 MB` FP32 (`61.02%`) | `29.35 MB` INT8 / `80.46 MB` FP32 (`26.73%`) | Enc: `24 MatMulInteger, 16 DQL`; Dec: `74 MatMulInteger, 51 DQL` |
| **Dynamic INT8 Per-Channel** | `127.74 MB` | `7.09 MB` INT8 / `4.52 MB` FP32 (`61.06%`) | `29.41 MB` INT8 / `80.46 MB` FP32 (`26.77%`) | Enc: `24 MatMulInteger, 16 DQL`; Dec: `74 MatMulInteger, 51 DQL` |

> **Why `80.46 MB` FP32 remains in the decoder**: `model.decoder.embed_tokens.weight` (`[51864, 384]`, `79.66 MB`) is an embedding lookup (`Gather`), not a `MatMul`, so `quantize_dynamic` retains it in FP32 while quantizing the LM head `MatMul` (`51864 x 384`). Addressing `embed_tokens.weight` is a key target for Phase 6 selective-precision optimization to reach the `<= 60 MB` target.

## 3. Benchmark Results (`dev-clean-100`, 4 threads, `allow_spinning=False`)

- **Dynamic INT8 Per-Tensor**: `6.50%` WER (`+0.33 pp`, `S=106, D=8, I=25`), `inf_RTF = 0.1039`, `inf_median = 0.8720 s`.
- **Dynamic INT8 Per-Channel**: **`6.21%` WER (`+0.05 pp`, `S=100, D=10, I=23`)**, **`inf_RTF = 0.0921`**, **`inf_median = 0.7658 s`** (`1.58x` faster than Compact FP32 `1.2122 s`).
