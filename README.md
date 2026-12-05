# Quantization for On-Device Speech Recognition Models

**Fitting speech recognition into mobile memory, latency, and power budgets.**

## Project Objective

This project optimizes a pretrained Automatic Speech Recognition (ASR) model (`openai/whisper-tiny.en`) using post-training quantization, deploys it to a physical Android device for fully offline inference, and experimentally evaluates:

- **Word Error Rate (WER)** across clean, noisy, and accented speech
- **Inference-only & end-to-end latency** and **Real-Time Factor (RTF)**
- **Serialized model size** and **peak memory (RAM/VRAM)**
- **Energy consumption** on-device
- **Layer-wise quantization sensitivity** to identify which layers require higher precision

The core research goal is to identify the quantization scheme and mobile runtime that satisfy device budgets with the smallest WER degradation, and to characterize which Whisper encoder/decoder layers are most sensitive to quantization.

## Architecture Overview

- **Primary Model**: `openai/whisper-tiny.en` (37,760,256 parameters)
- **Training/Reference Framework**: PyTorch + Hugging Face Transformers
- **Export & Quantization**: Optimum ONNX + ONNX Runtime native quantization APIs (FP16, Dynamic INT8, Static INT8, Selective-Precision)
- **Primary Mobile Runtime**: ONNX Runtime (PC & Android)
- **Secondary Mobile Runtime**: LiteRT / TFLite (with ExecuTorch as fallback)
- **Mobile App**: Kotlin + Android Studio (fully offline)
- **Datasets**:
  - Calibration: Disjoint `LibriSpeech train-clean-100` subset
  - Development / Tuning: `LibriSpeech dev-clean`
  - Final Evaluation: `LibriSpeech test-clean` and `test-other`
  - Robustness: Controlled noisy speech and licensed accented speech

## Current Verified Progress (Phases 0–4, Phase 6 & Phase 7B App Complete)

- **Environment**: Windows (PowerShell), Python 3.11.0 (`.venv`), NVIDIA RTX 2050 (4 GB VRAM, Driver 610.91 / CUDA 13.3 in `results/hardware_info.txt`), PyTorch `2.11.0+cu128`, Transformers `4.57.6`, Optimum `2.1.0`, Optimum ONNX `0.1.0`, ONNX `1.23.2`, ONNX Runtime `1.32.0`, Datasets `4.4.1`, NumPy `2.2.6`.
- **Target Android Hardware**: Samsung Galaxy A15 5G (`SM-A156E`, MediaTek MT6835 / Dimensity 6100+, Android 16, `arm64-v8a`, 8 GB RAM, 128 GB storage).
- **Phase 6 Verified Results (`dev-clean-100`, 4 CPU threads, `allow_spinning=False`)**:
  - **Root Cause of Static INT8 Collapse**: `100%` of the static WER collapse (`124.39%`–`256.44%`) came from the Static INT8 Encoder (`70.5%` rel L2 error, driven by encoder `FFN` and `layer_3`); Static INT8 Decoder alone preserved `7.40%`–`7.67%` screening WER.
  - **Selective Static (`StatEnc No-FFN + StatDec`)**: **`5.61%` WER** (`-0.56 pp` vs FP32), `0.0828` RTF, `0.7199 s` median.
  - **Best Android Candidate (`DynINT8 + EmbedINT8`)**: **`68.21 MB`** (`-56.5%` vs Compact FP32 `156.83 MB`), **`6.31%` WER (`+0.14 pp`)**, **`0.0682` RTF (`0.5577 s` median, `2.17x` speedup)**.
  - **Smallest Sub-60 MB Candidate (`DynINT8 + EmbedINT4`)**: `58.25 MB` (`22.06%` WER — exceeds `+1.0 pp` threshold).
- **Phase 7A / 7B (`EdgeASR` Native Kotlin App)**:
  - Phase 7A physical SM-A156E smoke test verified exact offline transcription (`"Artificial intelligence is transforming the future of mobile computing."`) on `sample.wav` (`4.872 s`): Compact FP32 `1095 ms` inf (`0.2248` RTF), Optimized INT8 `716 ms` inf (`0.1470` RTF).
  - Phase 7B full 4-tab Material 3 app built (`app-debug.apk`), adding live mic recording, SAF WAV import, 9-model support (`merged` + `separate`), `dev_clean_15` corpus WER, native parity check, 20 ms PSS/RSS memory sampling, `BatteryManager` energy profiling, and JSON/CSV export. Formal repeated Phase 7B physical device benchmark execution is pending USB connection.

## Proposed Device Targets (Provisional)

> **Note**: These targets are provisional until the target physical Android device is selected and profiled.

- Serialized model artifacts: `<= 60 MB`
- Compression ratio: `>= 2.5x` vs. FP32
- Peak application RAM: `<= 300 MB`
- Real-Time Factor (RTF): `< 1.0`
- Absolute WER increase: `<= 1.0` percentage point vs. FP32 baseline
- Energy consumption: Lower than FP32 on-device
- Execution mode: 100% offline inference

## Repository Structure

```text
ondevice_asr/
├── configs/        # Experiment, quantization, and decoding configs
├── data/           # Local sample audio (sample.wav) and dataset manifests
├── docs/           # Master plan, tech stack, experiment protocol, status
├── eval/           # Benchmarking, WER, memory, and robustness scripts
├── export/         # ONNX and secondary mobile runtime export scripts
├── mobile/         # Android Studio / Kotlin offline ASR application
├── models/         # Local FP32 and quantized model artifacts (git-ignored)
├── quant/          # Quantization & layer sensitivity analysis scripts
├── reports/        # Plots, tables, and final research report
├── results/        # Benchmark JSON/CSV logs and hardware info
├── scripts/        # Utility and automation scripts
├── src/            # Core modules and Phase 0 smoke-test scripts
├── tests/          # Pytest unit and integration tests
├── AGENTS.md       # Persistent engineering & agent constraints
└── requirements-lock.txt
```

## Reproducibility Instructions

1. **Activate the virtual environment** (Windows PowerShell):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Verify locked environment** (do not upgrade packages unnecessarily):
   ```powershell
   python --version
   pip check
   ```
3. **Prepare `LibriSpeech dev-clean` manifests**:
   ```powershell
   .\.venv\Scripts\python.exe scripts/prepare_librispeech.py --splits dev-clean --subset-size 100 --seed 42
   ```
4. **Run unit tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -m "not integration" -v
   ```
5. **Run formal FP32 benchmarks**:
   ```powershell
   .\.venv\Scripts\python.exe eval/benchmark_fp32.py --device cuda --limit 100 --mode accuracy
   .\.venv\Scripts\python.exe eval/benchmark_fp32.py --device cpu --limit 5 --perf-limit 5 --mode both
   ```

## Documentation Index

- [Master Implementation Plan](docs/MASTER_PLAN.md)
- [Technology Stack & Rationale](docs/TECH_STACK.md)
- [Experiment & Benchmarking Protocol](docs/EXPERIMENT_PROTOCOL.md)
- [Project Status Tracker](docs/PROJECT_STATUS.md)
- [ONNX Export & Validation](docs/ONNX_EXPORT.md)
- [Android Deployment Plan](docs/ANDROID_DEPLOYMENT_PLAN.md)
- [Graph Optimization & Speed Diagnosis](docs/GRAPH_OPTIMIZATION.md)
- [FP16 Conversion](docs/FP16_CONVERSION.md)
- [Dynamic INT8 Quantization](docs/DYNAMIC_QUANTIZATION.md)
- [Calibration Pipeline](docs/CALIBRATION.md)
- [Static INT8 Quantization](docs/STATIC_QUANTIZATION.md)
- [Layer Sensitivity & Static Failure Analysis](docs/LAYER_SENSITIVITY.md)
- [Embedding Compression](docs/EMBEDDING_COMPRESSION.md)
- [Selective-Precision Quantization](docs/SELECTIVE_PRECISION.md)
- [Android Setup & Build](docs/ANDROID_SETUP.md)
- [Android Implementation](docs/ANDROID_IMPLEMENTATION.md)
- [Android Smoke Test](docs/ANDROID_SMOKE_TEST.md)
- [Mobile Benchmarking Guide](docs/MOBILE_BENCHMARKING.md)
- [Mobile Energy & Battery Profiling](docs/MOBILE_ENERGY_MEASUREMENT.md)
- [EdgeASR Mobile User Guide](docs/MOBILE_USER_GUIDE.md)
- [Agent & Engineering Rules](AGENTS.md)
