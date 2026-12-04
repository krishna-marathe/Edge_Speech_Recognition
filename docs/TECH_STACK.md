# Technology Stack & Selection Rationale

All primary PC dependencies are locked in `requirements-lock.txt` (Python 3.11.0 in `.venv`).

## 1. Model & Core ML Framework

| Component | Selection | Verified Version | Rationale |
| :--- | :--- | :--- | :--- |
| **Primary Model** | `openai/whisper-tiny.en` | 37,760,256 params (151.04 MB FP32) | Smallest English Whisper variant; strong accuracy-to-size baseline for mobile quantization research, fits comfortably within 4 GB VRAM for PC baselines and targets `< 60 MB` after quantization. |
| **Deep Learning Framework** | PyTorch | `2.11.0+cu128` | Standard reference runtime for Whisper; provides CUDA acceleration on RTX 2050 and clean export paths. |
| **Model & Processor API** | Hugging Face `transformers` | `4.57.6` | Provides canonical `WhisperProcessor`, `WhisperForConditionalGeneration`, and deterministic `generate()` reference behavior. |

## 2. Export, Quantization & Inference Runtimes

| Component | Selection | Verified Version | Rationale |
| :--- | :--- | :--- | :--- |
| **ONNX Export** | `optimum` + `optimum-onnx` | `2.1.0` / `0.1.0` | Official Hugging Face exporter for encoder-decoder transformer architectures, including Whisper KV-cache (`decoder_with_past`) graphs. |
| **Graph Format** | ONNX | `1.23.2` | Portable, inspectable IR enabling node-level sensitivity analysis (`nodes_to_exclude`) and cross-platform deployment. |
| **Primary Runtime (PC & Android)** | ONNX Runtime (`onnxruntime` / `onnxruntime-android`) | `1.32.0` (PC) | Mature CPU Execution Provider (`CPUExecutionProvider` validated for Whisper IR 8 / Opset 18 in Phase 2), native Dynamic & Static INT8 quantization APIs (`onnxruntime.quantization`), and `com.microsoft.onnxruntime:onnxruntime-android` AAR support. |
| **Secondary Runtime** | LiteRT / TFLite (fallback: ExecuTorch) | *Not yet installed* | Provides an independent mobile runtime comparison point (FlatBuffer/XNNPACK or ExecuTorch PTE) to test whether runtime choice shifts the latency/memory/WER Pareto frontier. |

> **Compatibility Note**: Installing LiteRT/TFLite (`ai-edge-litert`, `onnx2tf`, `tensorflow`) or `executorch` in `.venv` may conflict with `numpy==2.2.6`, `protobuf==7.36.2`, or `torch==2.11.0+cu128`. Phase 5 conversions should use a separate isolated virtual environment if conflicts arise.

## 3. Data, Evaluation & Analysis

| Component | Selection | Verified Version | Rationale |
| :--- | :--- | :--- | :--- |
| **Datasets** | `datasets` (LibriSpeech + robustness sets) | `4.4.1` | Standardized ASR benchmark splits (`train-clean-100` for calibration, `dev-clean` for tuning, `test-clean`/`test-other` for final eval). |
| **Audio I/O & DSP** | `librosa`, `soundfile`, `soxr`, `torchaudio` | `0.11.0`, `0.14.0`, `1.2.0`, `2.11.0` | Consistent 16 kHz mono resampling and waveform loading. |
| **WER & Text Metrics** | `jiwer` | `4.0.0` | Standard, reproducible Word Error Rate (WER) and Character Error Rate (CER) computation. |
| **Analysis & Plotting** | `numpy`, `pandas`, `matplotlib` | `2.2.6`, `3.1.2`, `3.11.2` | Tabular aggregation and publication-ready Pareto/sensitivity plots. |
| **Testing** | `pytest` | `9.2.0` | Unit and integration tests for dataset split isolation, preprocessing parity, and metric correctness. |

## 4. Mobile Application

| Component | Selection | Status | Rationale |
| :--- | :--- | :--- | :--- |
| **Android App** | Kotlin + Android Studio | *Planned (Phase 7)* | Native Android integration for `onnxruntime-android` (and secondary runtime), direct `AudioRecord` / offline WAV testing, and accurate PSS/RSS memory and battery/energy profiling on physical hardware. |
