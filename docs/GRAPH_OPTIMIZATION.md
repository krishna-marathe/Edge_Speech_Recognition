# Phase 3A: ONNX Graph Optimization & Runtime Performance Diagnosis

## 1. Weight Duplication Analysis (`export/analyze_weights.py`)

Inspected `models/whisper-tiny-en-onnx-fp32/` (`results/phase3/weight_duplication_analysis.json`):
- **Total initializers**: `257` tensors (`423,849,984` bytes / `423.85 MB`)
- **Unique initializers**: `168` tensors (`230,704,128` bytes / `230.70 MB`)
- **Cross-graph duplication**: **`193,145,856` bytes (`45.57%`)** duplicated across `decoder_model.onnx` and `decoder_with_past_model.onnx` (`89` identical tensors).
- **Within-graph tied-weight duplication**: `model.decoder.embed_tokens.weight` (`[51864, 384]`, `79,663,104` bytes) and the transposed LM head MatMul weight (`[384, 51864]`, `79,663,104` bytes) are exact transposes of each other.

## 2. Compact FP32 Baseline (`export/optimize_onnx.py`)

Re-exported from `models/whisper-tiny-en-fp32/` with `no_post_process=False` to `models/whisper-tiny-en-onnx-fp32-compact/` (removing redundant unmerged `decoder_model.onnx` and `decoder_with_past_model.onnx` after `decoder_model_merged.onnx` was verified):
- `encoder_model.onnx`: `32,878,338` bytes (`32.88 MB`)
- `decoder_model_merged.onnx`: `118,447,558` bytes (`118.45 MB`, tied-weight deduplicated + `If` node merging prefill/past branches)
- Supporting assets (10 files): `5,502,258` bytes (`5.50 MB`)
- **Complete Compact FP32 Dir**: **`156,828,154` bytes (`156.83 MB`)** — **`-63.50%` (`2.74x` smaller)** than unmerged ONNX FP32 (`429.64 MB`), matching PyTorch FP32 (`156.56 MB`).
- **100-Sample Accuracy**: `6.17%` WER (`S=102, D=7, I=23`, `0.0000 pp` diff vs PyTorch FP32).

## 3. ONNX Runtime CPU Performance Diagnosis (`eval/diagnose_ort_perf.py`)

1. **KV-Cache Verification**: Confirmed active on both unmerged (`step0=0.041 s`, `10` cached steps `6.91 ms/step`) and compact (`step0=0.044 s`, `10` cached steps `10.07 ms/step`).
2. **Root Cause of Initial Slowdown**: `ORTModelForSpeechSeq2Seq` creates multiple `InferenceSession` instances (encoder + decoder), each with its own intra-op thread pool. With ORT's default `session.intra_op.allow_spinning = 1`, idle sessions' worker threads spin-wait on CPU cores and cause severe scheduling contention at 4 threads.
3. **Measured Impact (`threads=4`, 5-clip repeated)**:
   - `onnx_fp32_compact` (`spin=1`): `inf_RTF = 0.3503`, `inf_median = 2.8365 s`
   - `onnx_fp32_compact` (`spin=0`): **`inf_RTF = 0.1071`**, **`inf_median = 0.8624 s`** (**3.29x faster**)
   - `onnx_fp32_unmerged` (`spin=0`): **`inf_RTF = 0.0877`**, **`inf_median = 0.7003 s`**
4. **Fixed Runtime Configuration**: `CPUExecutionProvider`, `intra_op_num_threads=4`, `inter_op_num_threads=1`, `allow_spinning=False`, `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`.
