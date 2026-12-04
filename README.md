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

## Current Verified Progress (Phase 0 & Phase 1 Dev Complete)

- **Environment**: Windows (PowerShell), Python 3.11.0 (`.venv`), NVIDIA RTX 2050 (4 GB VRAM, Driver 610.91 / CUDA 13.3 in `results/hardware_info.txt`), PyTorch `2.11.0+cu128`, Transformers `4.57.6`, Optimum `2.1.0`, Optimum ONNX `0.1.0`, ONNX `1.23.2`, ONNX Runtime `1.32.0`, Datasets `4.4.1`, NumPy `2.2.6`. All dependencies passed `pip check` and import verification.
- **Model Downloaded**: `openai/whisper-tiny.en` saved locally in FP32 at `models/whisper-tiny-en-fp32/` (`37,760,256` parameters, `151.04 MB` raw FP32 weight size; `151,060,136` bytes `model.safetensors`, `156.56 MB` complete artifact directory).
- **Phase 0 Smoke Test (`src/inference.py` on `data/sample.wav`)**:
  - Audio duration: `4.872 s`, Inference latency: `2.044 s` (initial) / `3.084 s` (re-verified), Precision / Device: `torch.float32` / `cuda` (**not** a formal benchmark).
- **Phase 1 Formal FP32 Benchmarks (`LibriSpeech dev-clean-100`, seed 42, 40 speakers)**:
  - **5-sample CUDA (`cuda_20261204T180028Z`)**: WER `4.58%` (`S=4, D=0, I=2`), Performance (`3` warm-ups, `5` reps/clip) `inf_RTF=0.0704`, `e2e_RTF=0.0735`, `inf_median=0.4939 s`, `e2e_median=0.5165 s`, Peak CUDA allocated `191.73 MB`, Peak sampled RSS `1517.78 MB`.
  - **5-sample CPU (`cpu_20261204T180124Z`, 4 threads)**: WER `4.58%` (`S=4, D=0, I=2`), Performance `inf_RTF=0.1628`, `e2e_RTF=0.1651`, `inf_median=1.3305 s`, `e2e_median=1.3478 s`, Peak sampled RSS `969.60 MB`.
  - **100-sample CUDA (`cuda_20261204T180247Z`)**: WER `6.17%` (`S=102, D=7, I=23`, `2140` ref words, `766.96 s` audio), `inf_RTF=0.0759`, `e2e_RTF=0.0798`, Peak CUDA allocated `191.73 MB`, Peak sampled RSS `1514.57 MB`.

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
- [Agent & Engineering Rules](AGENTS.md)
