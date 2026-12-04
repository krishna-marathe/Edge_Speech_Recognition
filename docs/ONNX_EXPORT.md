# FP32 ONNX Export & Validation

## 1. Export Configuration & Command

- **Config**: `configs/onnx_export.yaml`
- **Script**: `export/export_onnx.py` (invokes `optimum.exporters.onnx.main_export`)
- **Command**:
  ```powershell
  .\.venv\Scripts\python.exe export/export_onnx.py
  ```
- **Settings**:
  - Source: `models/whisper-tiny-en-fp32/`
  - Output: `models/whisper-tiny-en-onnx-fp32/`
  - Task: `automatic-speech-recognition-with-past`
  - Precision / Device: `fp32` on `cpu`
  - `no_post_process: true`, `monolith: false`, `optimize: null`, `slim: false`, `local_files_only: true`
  - Exporter versions: `torch==2.11.0+cu128`, `transformers==4.57.6`, `optimum==2.1.0`, `optimum-onnx==0.1.0`, `onnx==1.23.2`, `onnxruntime==1.32.0`

## 2. Exported Graph Architecture & Model Size Accounting

Exporting with `no_post_process=True` keeps the three graphs separate and independently inspectable/quantizable:

| Artifact | Size (bytes) | Size (MB) | IR / Opset | Nodes | Initializers |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `encoder_model.onnx` | 32,878,338 | 32.8783 | IR 8 / Opset 18 (`ai.onnx`) | 305 | 67 (`32.8335 MB`) |
| `decoder_model.onnx` | 197,995,600 | 197.9956 | IR 8 / Opset 18 (`ai.onnx`) | 657 | 101 (`197.8706 MB`) |
| `decoder_with_past_model.onnx` | 193,258,995 | 193.2590 | IR 8 / Opset 18 (`ai.onnx`) | 594 | 89 (`193.1459 MB`) |
| Supporting assets (10 files) | 5,502,258 | 5.5023 | — | — | — |
| **Complete ONNX Package** | **429,635,191** | **429.6352** | — | **1,556** | **257** |

**Comparison vs. PyTorch FP32**:
- Original PyTorch parameter storage: `151,041,024` bytes (`151.04 MB`, `37,760,256` params)
- Original `model.safetensors`: `151,060,136` bytes (`151.0601 MB`)
- Original complete PyTorch dir: `156,562,394` bytes (`156.5624 MB`)
- **Weight Duplication Finding**: Unmerged `decoder_model.onnx` and `decoder_with_past_model.onnx` duplicate the decoder weights and LM head (`51864 x 384`), inflating the total ONNX FP32 package to `429.64 MB` (`2.74x` larger than PyTorch FP32) and increasing peak sampled CPU RSS (`1551.09 MB` vs. `972.08 MB`). Subsequent quantization phases (Phases 3–6) must address this via INT8/FP16 compression and/or merged-decoder evaluation.

## 3. Graph Inspection & Operator Profile

All three graphs passed `onnx.checker.check_model` and `ort.InferenceSession` initialization (`results/onnx_fp32/graph_inspection.json`). Zero custom operator domains or external `.onnx.data` files are used (`ai.onnx` only). Key operators:
- `encoder_model.onnx`: `MatMul=32`, `Conv=2`, `Softmax=4`, `LayerNormalization=9`, `Erf=6`
- `decoder_model.onnx`: `MatMul=57`, `Softmax=8`, `LayerNormalization=13`, `Erf=4`
- `decoder_with_past_model.onnx`: `MatMul=49`, `Softmax=8`, `LayerNormalization=13`, `Erf=4`

## 4. Numerical & Transcription Parity (`export/validate_onnx.py`)

Validated on `data/sample.wav` (`results/onnx_fp32/parity_validation.json`):
- **Encoder `last_hidden_state`**: `max_abs_diff = 2.62e-5`, `mean_abs_diff = 1.29e-6`, `rel_l2_error = 1.58e-6`
- **Decoder initial logits**: `max_abs_diff = 5.34e-5`, `mean_abs_diff = 1.82e-5`, `rel_l2_error = 3.47e-6`
- **Decoder cached step logits**: `max_abs_diff = 5.34e-5`, `mean_abs_diff = 1.85e-5`, `rel_l2_error = 2.37e-6`
- **Transcription match**: Exact match (`"Artificial intelligence is transforming the future of mobile computing."`)
- Note: Optimum's export-time dummy-input check emitted an `atol=1e-5` warning (`max diff = 1.29e-3` on random inputs), whereas real speech inputs exhibit `~2.6e-5`–`5.3e-5` FP32 rounding differences and **0.0000 pp WER difference** on all 100 `dev-clean` samples.
