# Phase 3B: FP16 Conversion & CPU Runtime Evaluation

## 1. Conversion Method (`quant/fp16.py`)

- **Tooling**: `onnxruntime.transformers.float16.convert_float_to_float16` (`keep_io_types=True`, `min_positive_val=1e-7`, `max_finite_val=1e4`, `op_block_list=["Softmax", "LayerNormalization", "SimplifiedLayerNormalization", "Range", "Where", "Resize"]`).
- **Graph Compatibility Finding**:
  - Converting `decoder_model_merged.onnx` directly fails ORT load with `Subgraph output (logits) is an outer scope value being returned directly` inside the `If` subgraph.
  - Converting separate graphs first and calling `merge_decoders` afterward fails `onnx.checker` topological sort on `*_cast_to_fp32` nodes inside `optimum::if`.
  - **Working Strategy**: Convert the three separate graphs (`encoder_model.onnx`, `decoder_model.onnx`, `decoder_with_past_model.onnx`) from `models/whisper-tiny-en-onnx-fp32/` to `models/whisper-tiny-en-onnx-fp16/` without merging.

## 2. Storage & Precision Breakdown

- **Complete FP16 Dir**: **`217.93 MB`** (`217,927,139` bytes; `1.97x` smaller than unmerged FP32 `429.64 MB`, but larger than compact FP32 `156.83 MB` due to unmerged decoder weight duplication).
- `encoder_model.onnx`: `16,402,944` B `FLOAT16` + `27,648` B `FLOAT` (`18` retained FP32 tensors)
- `decoder_model.onnx`: `98,915,328` B `FLOAT16` + `39,936` B `FLOAT` (`26` retained FP32 tensors)
- `decoder_with_past_model.onnx`: `96,552,960` B `FLOAT16` + `39,936` B `FLOAT` (`26` retained FP32 tensors)

## 3. CPU Runtime Behavior & Benchmark Results

- **Runtime Note**: `CPUExecutionProvider` executes this model as **FP16-storage / mixed-precision** (converting FP16 tensors back to FP32 compute where native CPU FP16 kernels are unavailable). We do **not** claim native hardware FP16 compute on PC CPU.
- **100-Sample Accuracy**: **`6.17%` WER** (`S=102, D=7, I=23`, `0.0000 pp` diff vs FP32).
- **5-Sample Performance** (4 threads, `allow_spinning=False`): `inf_RTF = 0.1106`, `e2e_RTF = 0.1125`, `inf_median = 1.0340 s`.
