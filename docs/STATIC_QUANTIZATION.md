# Phase 4: Static INT8 QDQ Quantization Results & Findings

## 1. Quantization Configuration (`configs/static_quantization.yaml`, `quant/static_int8.py`)

- **Pre-processing**: `onnxruntime.quantization.shape_inference.quant_pre_process` on separate FP32 graphs (`encoder_model.onnx`, `decoder_model.onnx`, `decoder_with_past_model.onnx`).
- **Format & Types**: `QuantFormat.QDQ`, `weight_type=QuantType.QInt8` (per-channel symmetric), `op_types_to_quantize=["MatMul", "Gemm"]` (plus `"Conv"` in Stage D).
- **Post-Quantization Merging**: `optimum.onnx.graph_transformations.merge_decoders(..., strict=False)` succeeded on all QDQ decoder pairs (`merge=merged_successfully`).

## 2. Key Technical Findings & Failures

1. **Symmetric `QInt8` Activations Failed (`pilot10`)**:
   - `ActivationSymmetric=True` with `QuantType.QInt8` collapsed completely (`sample.wav` hallucinated; 5-sample WER = `247.33%`) due to asymmetric Transformer activations (GELU, Softmax, LayerNorm).
   - Switching to asymmetric **`QuantType.QUInt8`** (`ActivationSymmetric=False`) restored `sample.wav` transcription (`"Artificial intelligence is transforming the future of mobile computing."`) and improved 5-sample pilot WER from `247.33%` to `140.46%`.
2. **`Percentile` & `Entropy` Crashed in ORT `HistogramCalibrator`**:
   - On `encoder_model.onnx` at `100` utterances, `Percentile` failed with `bad allocation` (host RAM exhaustion from `1500x1500` self-attention histograms).
   - Even at `10` utterances, `Percentile` crashed on `decoder_with_past_model.onnx` with `ValueError: setting an array element with a sequence... inhomogeneous shape` because ORT's `HistogramCalibrator` calls `np.asarray()` across variable-length KV-cache tensors (`past_decoder_sequence_length` varies across decoding steps).
3. **`minmax_500` Deferred**: `minmax_200` took `1071.0 s` (~18 min) of CPU calibration; `minmax_500` was deferred (~45 min projected) in accordance with Phase 4 runtime prioritization.

## 3. Measured Results (`dev-clean-100`, 4 CPU Threads, `allow_spinning=False`)

| Candidate | Calib Utterances (Past Records) | Complete Size (MB) | WER (%) | Inf RTF | Inf Median (s) | Sampled Peak RSS (MB) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **ONNX FP32 Compact** | 0 | `156.83` | `6.17%` | `0.1510` | `1.2122` | `1513.56` |
| **DynINT8 Per-Channel** | 0 | `127.74` | **`6.21%`** | `0.0921` | `0.7658` | `1074.93` |
| **Static MinMax-50 (`QUInt8`)** | 50 (199) | `127.79` | `150.75%` | `0.0681` | `0.6615` | `1066.49` |
| **Static MinMax-100 (`QUInt8`)** | 100 (397) | `127.79` | `124.39%` | **`0.0687`** | **`0.5690`** | `1070.35` |
| **Static MinMax-200 (`QUInt8`)** | 200 (797) | `127.79` | `107.24%` | `0.0699` | `0.6841` | `1067.74` |
| **Static MinMax-100 + Conv** | 100 (397) | `126.20` | `123.60%` | `0.1454` | `0.6873` | `1070.93` |

**Conclusion**: Static `MinMax` QDQ quantization of all Transformer `MatMul`s is **~1.35x–2.13x faster** (`0.569 s` median vs `0.766 s` DynINT8 / `1.212 s` FP32), but suffers severe WER degradation (`107%–151%` due to insertion/hallucination loops from static activation range clipping on attention `QK^T` / `Attn*V` and GELU outliers). **Dynamic INT8 Per-Channel (`6.21%` WER, `0.0921` RTF)** remains the best accuracy-preserving quantized model prior to Phase 6 selective-precision.
