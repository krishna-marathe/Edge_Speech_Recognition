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

## Current Verified Progress (Phase 0, Phase 1, & Phase 2 PC Complete)

- **Environment**: Windows (PowerShell), Python 3.11.0 (`.venv`), NVIDIA RTX 2050 (4 GB VRAM, Driver 610.91 / CUDA 13.3 in `results/hardware_info.txt`), PyTorch `2.11.0+cu128`, Transformers `4.57.6`, Optimum `2.1.0`, Optimum ONNX `0.1.0`, ONNX `1.23.2`, ONNX Runtime `1.32.0`, Datasets `4.4.1`, NumPy `2.2.6`. All dependencies passed `pip check` and import verification.
- **Models**:
  - PyTorch FP32 (`models/whisper-tiny-en-fp32/`): `37,760,256` params, `151.0601 MB` (`model.safetensors`), `156.5624 MB` complete dir.
  - ONNX FP32 (`models/whisper-tiny-en-onnx-fp32/`): `encoder_model.onnx` (`32.8783 MB`), `decoder_model.onnx` (`197.9956 MB`), `decoder_with_past_model.onnx` (`193.2590 MB`), `429.6352 MB` complete dir (unmerged decoder weights).
- **Phase 1 & Phase 2 Verified Benchmarks (`LibriSpeech dev-clean-100`, seed 42, 4 CPU threads)**:
  - **PyTorch FP32 CUDA (100 samples)**: WER `6.17%` (`S=102, D=7, I=23`), `inf_RTF=0.0759`, `e2e_RTF=0.0798`, Peak CUDA `191.73 MB`.
  - **PyTorch FP32 CPU (100 samples)**: WER `6.17%` (`S=102, D=7, I=23`), `inf_RTF=0.1693`, `e2e_RTF=0.1732`, `inf_median=1.2035 s`, Peak sampled RSS `972.08 MB`.
  - **ONNX FP32 CPU (100 samples)**: WER `6.17%` (`S=102, D=7, I=23`, **0.0000 pp diff**), `inf_RTF=0.2233`, `e2e_RTF=0.2279`, `inf_median=1.1503 s`, Peak sampled RSS `1551.09 MB`.
- **Phase 3 Verified Results (`dev-clean-100`, 4 CPU threads, `allow_spinning=False`)**:
  - **ONNX FP32 Compact**: `156.83 MB` (`-63.50%` vs unmerged `429.64 MB`), `6.17%` WER, `inf_RTF=0.1510` (`inf_median=1.2122 s`).
  - **ONNX FP16-Storage**: `217.93 MB` (unmerged; CPU FP16-storage/FP32-compute), `6.17%` WER, `inf_RTF=0.1106` (`inf_median=1.0340 s`).
  - **ONNX Dynamic INT8 Per-Tensor**: `127.34 MB`, `6.50%` WER (`+0.33 pp`), `inf_RTF=0.1039` (`inf_median=0.8720 s`).
- **Phase 4 Verified Results (`dev-clean-100`, 4 CPU threads, `allow_spinning=False`)**:
  - Disjoint `train-clean-100` calibration manifests (`50`, `100`, `200`, `500` utterances) prepared via streaming.
  - Static `MinMax` (`QUInt8` asymmetric activations) achieved **`0.5690 s` median latency** (`0.0687` RTF at `100` samples, `127.79 MB`), faster than Dynamic INT8 (`0.7658 s`), but degraded WER to `107.24%–150.75%` due to static activation clipping on Transformer attention/GELU outliers.
  - **Best Quantized Model So Far**: **Dynamic INT8 Per-Channel** (`127.74 MB`, `6.2150%` WER, `0.0921` RTF).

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
- [Agent & Engineering Rules](AGENTS.md)
