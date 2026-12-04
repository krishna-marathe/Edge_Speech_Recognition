# AGENTS.md — Persistent Engineering Instructions

This file defines mandatory rules, constraints, and conventions for any AI coding agent or contributor working in this repository.

## 1. Project Scope & Role

- **Project**: Quantization for On-Device Speech Recognition Models: Fitting speech recognition into mobile memory, latency and power budgets.
- **Primary Model**: `openai/whisper-tiny.en` (saved locally in FP32 at `models/whisper-tiny-en-fp32/`).
- **Target Deployment**: Physical Android device (Kotlin + Android Studio), fully offline inference.

## 2. Critical Engineering Rules

1. **Baseline First**: Establish and verify the reproducible FP32 baseline before evaluating any quantized or exported model.
2. **Fair Comparisons**: Use identical model checkpoints, audio samples, preprocessing (16 kHz mono PCM/float32), text normalization, and decoding settings (`do_sample=False`, `num_beams=1`, locked `generation_config`) across all experiments.
3. **Strict Data Separation**: Keep calibration (`LibriSpeech train-clean-100` subset), development/tuning (`LibriSpeech dev-clean`), and final evaluation (`LibriSpeech test-clean`, `test-other`, plus robustness sets) strictly disjoint. Never calibrate on dev or test data.
4. **Honest Size Accounting**: Report actual serialized model size on disk (including quantization metadata, external data files, and retained high-precision parameters/embeddings/vocab), not just theoretical parameter-count math.
5. **Measure, Don't Assume**: Measure actual latency, RTF, and peak memory on target hardware rather than assuming smaller weights automatically yield faster inference.
6. **Rigorous Timing**: Use warm-up runs, repeated iterations, and explicit `torch.cuda.synchronize()` around GPU timing.
7. **Separate Latency Breakdowns**: Report inference-only (model forward/generation) and end-to-end (audio load + preprocessing + inference + decoding) latency separately.
8. **Component-Level Evaluation**: Evaluate encoder and decoder quantization independently (and with/without KV-cache) before combining them.
9. **Selective Precision**: Preserve quantization-sensitive operations (e.g., LayerNorm, Softmax, attention projections, or decoder head if needed) in higher precision when justified by sensitivity analysis.
10. **Full Provenance**: Record exact environment versions (`requirements-lock.txt`), hardware specs, thread counts, random seeds, config files, and dataset sample IDs for every benchmark run.
11. **Physical Device Validation**: Measure final latency, memory, and energy/battery impact on a physical Android device—emulators are not valid performance benchmarks.
12. **Zero Fabrication**: Never fabricate, interpolate, or estimate benchmark numbers, WER scores, memory readings, or test results. Report only directly observed tool/script outputs.
13. **Explicit Failure Reporting**: Document unsupported operators, conversion failures, accuracy regressions, and runtime limitations explicitly.
14. **Simplicity & Modularity**: Avoid unnecessary architectural complexity. Keep scripts modular, readable, documented, and covered by `pytest` tests in `tests/`.

## 3. Environment & Repository Hygiene

- **Python Environment**: Windows + PowerShell, Python 3.11.0 in `.venv`. Do **not** reinstall or upgrade existing dependencies unnecessarily (`requirements-lock.txt` is locked).
- **Secondary Runtime Isolation**: If Phase 5 (LiteRT/TFLite or ExecuTorch) requires packages that conflict with `requirements-lock.txt` (e.g., `numpy==2.2.6`, `protobuf==7.36.2`, `torch==2.11.0+cu128`), use a separate virtual environment rather than mutating `.venv`.
- **Large Artifacts & Secrets**: Never commit `.venv/`, `models/`, downloaded datasets (`data/` beyond small sample fixtures), caches, or credentials to Git.
- **No Destructive Shortcuts**: Do not download large datasets or overwrite existing models without explicit justification. Do not disable TLS verification or modify global system settings.
- **Preserve Working Code**: Do not modify `src/download_model.py` or `src/inference.py` smoke-test behavior unless explicitly tasked to refactor them.

## 4. Directory Conventions

- `configs/` — Experiment, quantization, and decoding configuration files (YAML/JSON).
- `data/` — Small local audio fixtures (`sample.wav`) and dataset manifests/splits (large datasets excluded via `.gitignore`).
- `docs/` — Architecture, master plan, experiment protocol, and project status.
- `eval/` — Baseline & quantized evaluation, WER computation, and robustness scripts.
- `export/` — ONNX and mobile runtime export/validation scripts.
- `mobile/` — Android Studio / Kotlin application source.
- `models/` — Local model checkpoints and exported artifacts (excluded from Git).
- `quant/` — FP16, dynamic INT8, static INT8, and selective-precision quantization scripts.
- `reports/` — Generated plots, tables, and final research report assets.
- `results/` — Structured benchmark outputs (JSON/CSV) and hardware logs.
- `scripts/` — Helper CLI utilities and automation scripts.
- `src/` — Core shared modules and initial smoke-test scripts.
- `tests/` — `pytest` unit and integration tests.
