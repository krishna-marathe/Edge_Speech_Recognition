# Master Implementation Plan

## Overview

This roadmap covers Phases 0–9 for optimizing `openai/whisper-tiny.en` via quantization and deploying it on a physical Android device for fully offline speech recognition.

---

## Phase 0: Environment Setup & Functional Inference — **Completed**

- **Activities**:
  - Set up Python 3.11.0 `.venv` and lock dependencies (`requirements-lock.txt`).
  - Record GPU/driver baseline (`results/hardware_info.txt`).
  - Download `openai/whisper-tiny.en` in FP32 to `models/whisper-tiny-en-fp32/` (`src/download_model.py`).
  - Run functional smoke test on `data/sample.wav` (`src/inference.py`).
- **Verified Outcome**: `37,760,256` parameters (`151.04 MB`), CUDA smoke test `2.044 s` latency on `4.872 s` audio (`RTF 0.4195`).

---

## Phase 1: Reproducible FP32 Baseline Benchmarking & Dataset Preparation

- **Objectives**:
  - Lock deterministic preprocessing (16 kHz mono float32, Whisper log-Mel spectrogram) and decoding (`do_sample=False`, `num_beams=1`) in `configs/`.
  - Prepare disjoint dataset manifests for:
    - Calibration: `LibriSpeech train-clean-100` subset (fixed sample IDs & seed)
    - Development/Tuning: `LibriSpeech dev-clean`
    - Final Evaluation: `LibriSpeech test-clean` and `test-other`
  - Implement formal benchmarking pipeline in `eval/` measuring:
    - Normalized WER (`jiwer`)
    - Warm-up + repeated inference-only and end-to-end latency (mean, median, p95) and RTF
    - Peak memory (CUDA VRAM + process RSS on CPU)
    - Serialized model size on disk
  - Run formal FP32 baselines on PC CPU and PC CUDA, plus `pytest` unit tests in `tests/`.
- **Acceptance Criteria**:
  - Reproducible FP32 WER, latency, RTF, and memory numbers logged to `results/` with full provenance.
  - Zero overlap between calibration, dev, and test sample IDs verified by automated tests.

---

## Phase 2: ONNX Export, Encoder/Decoder Validation & Early Android Compatibility

- **Objectives**:
  - Export `models/whisper-tiny-en-fp32/` to ONNX using `optimum-onnx` (`export/`), separating encoder and decoder (and evaluating KV-cache / `decoder_with_past` support).
  - Verify numerical equivalence (max/mean logit diff, token match, and `dev-clean` WER parity) between PyTorch FP32 and ONNX Runtime FP32.
  - Verify ONNX opset compatibility with `onnxruntime-android` early to catch unsupported operators before investing in quantization.
- **Acceptance Criteria**:
  - ONNX FP32 `dev-clean` WER matches PyTorch FP32 within negligible numerical tolerance (`<= 0.1` pp).
  - Encoder/decoder ONNX graphs load and run on PC ONNX Runtime and pass Android opset/runtime compatibility checks.

---

## Phase 3: FP16 Conversion & Dynamic INT8 Quantization

- **Objectives**:
  - Generate FP16 ONNX models and Dynamic INT8 ONNX models (`quant/`) using ONNX Runtime native quantization APIs.
  - Evaluate encoder-only, decoder-only, and full-model quantization independently on `dev-clean`.
  - Measure actual serialized disk size, CPU latency/RTF, peak RAM, and WER.
- **Acceptance Criteria**:
  - Complete comparison table of PyTorch FP32 vs. ONNX FP32 vs. ONNX FP16 vs. ONNX Dynamic INT8 (encoder, decoder, combined) on `dev-clean`.
  - Any unsupported ops or accuracy regressions documented explicitly.

---

## Phase 4: Static INT8 Quantization with Representative Calibration Data

- **Objectives**:
  - Build calibration data readers using the disjoint `LibriSpeech train-clean-100` subset (distinct encoder mel-spectrogram and decoder autoregressive/teacher-forced calibration inputs).
  - Apply Static INT8 quantization (QDQ / QOperator formats) via ONNX Runtime native APIs, testing calibration methods (MinMax, Entropy, Percentile).
  - Evaluate encoder-only, decoder-only, and full-model Static INT8 on `dev-clean`.
- **Acceptance Criteria**:
  - Static INT8 models exported, serialized sizes measured, and `dev-clean` WER/latency/memory benchmarked against Phase 3.

---

## Phase 5: Secondary Mobile Runtime Conversion & Validation

- **Objectives**:
  - Convert Whisper Tiny EN to **LiteRT / TFLite** (primary secondary runtime) or **ExecuTorch** (fallback) in an isolated environment if needed to avoid `.venv` dependency conflicts.
  - Validate numerical parity, serialized size, and PC runtime execution; document any op conversion gaps or unsupported dynamic control flow (especially in autoregressive decoding).
- **Acceptance Criteria**:
  - Working secondary runtime artifact (or documented technical blocker if conversion fails) with PC parity and size/latency measurements.

---

> **Execution Order Note**: Phase 6 (Layer Sensitivity, Selective Precision & Embedding Compression) was intentionally executed before Phase 5 (Secondary Mobile Runtime) to resolve the Static INT8 accuracy collapse and the 79.66 MB embedding size bottleneck first. Phase 5 remains a required milestone.

## Phase 6: Layer Sensitivity Analysis, Selective Precision & Embedding Compression — *(Executed before Phase 5)*

- **Objectives**:
  - Systematically profile quantization sensitivity per layer/block/op type (e.g., first/last encoder layers, cross-attention, self-attention projections, FFN, LayerNorm, Softmax, LM head) on `dev-clean`.
  - Design selective/mixed-precision INT8+FP16/FP32 configurations (`nodes_to_exclude` / `op_types_to_quantize`) that keep sensitive layers in higher precision.
- **Acceptance Criteria**:
  - Ranked layer sensitivity analysis identifying the most quantization-sensitive Whisper components.
  - Selective-precision candidate meeting provisional `<= 1.0` pp WER increase and `<= 60 MB` size budget on `dev-clean`.

---

## Phase 7: Android Deployment & On-Device Benchmarking — *(7A Preliminary Verified; 7B App Built)*

- **Objectives**:
  - Build a clean, fully offline Kotlin + Android Studio app (`mobile/`, `EdgeASR`) integrating ONNX Runtime Mobile `1.32.0` (and secondary runtime if viable).
  - Implement on-device 16 kHz audio capture / SAF WAV import / `dev_clean_15` dataset loading, mel-spectrogram preprocessing, autoregressive decoding (`merged` and `separate` layouts), native parity check, and timing/memory/energy instrumentation.
  - Benchmark on a **physical Android device** (`SM-A156E`): cold model load time, inference-only latency, end-to-end latency, RTF, 20 ms sampled PSS/RSS RAM, `dev_clean_15` WER, and `BatteryManager` energy consumption.
- **Acceptance Criteria**:
  - Offline ASR runs end-to-end on physical Android hardware (Phase 7A verified on `SM-A156E`).
  - Formal repeated Phase 7B physical device measurements collected for FP32/FP16/INT8/selective-precision candidates.

---

## Phase 8: Robustness Testing, Thread-Count Experiments & Final Selection

- **Objectives**:
  - Run final locked evaluation on `LibriSpeech test-clean` and `test-other` (never used during tuning).
  - Evaluate robustness on controlled noisy speech (e.g., additive noise at varying SNR) and licensed accented speech.
  - Run CPU thread-count scaling experiments (e.g., 1, 2, 4, 6, 8 threads) and runtime comparison (ONNX Runtime vs. LiteRT/ExecuTorch) on the physical Android device.
  - Select final recommended model + runtime configuration.
- **Acceptance Criteria**:
  - Complete Pareto analysis (WER vs. latency/RTF vs. size vs. RAM vs. energy) across all test splits and conditions.

---

## Phase 9: Research Report, Documentation & Demonstration

- **Objectives**:
  - Generate publication-quality plots and summary tables in `reports/`.
  - Author the final research report synthesizing methodology, layer sensitivity findings, on-device trade-offs, and limitations.
  - Prepare reproducible demo artifacts and clean repository state.
- **Acceptance Criteria**:
  - Final report complete, all claims backed by logged experimental outputs in `results/`, and `pytest` suite passing.
