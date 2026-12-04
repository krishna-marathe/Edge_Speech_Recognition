# Project Status Tracker

Last Updated: 2026-12-04

## Summary

| Phase | Title | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Environment setup & functional inference | **Completed** | `.venv` verified; FP32 model downloaded; CUDA smoke test passed |
| **Foundation** | Project documentation & repo hygiene | **In Progress** | Creating `README.md`, `docs/*`, `AGENTS.md`, `.gitignore` |
| **Phase 1** | Reproducible FP32 baseline & dataset prep | **Dev Complete** | Pipeline, tests, `dev-clean` manifests, 5-sample CPU/CUDA & 100-sample CUDA verified; full `test-*` & Android FP32 baselines pending |
| **Phase 2** | ONNX export, encoder/decoder validation & early Android check | **Pending** | Depends on Phase 1 |
| **Phase 3** | FP16 conversion & dynamic INT8 quantization | **Pending** | Depends on Phase 2 |
| **Phase 4** | Static INT8 quantization with calibration data | **Pending** | Depends on Phase 1 & 2 |
| **Phase 5** | Secondary mobile runtime conversion & validation | **Pending** | Likely requires isolated env for LiteRT/ExecuTorch |
| **Phase 6** | Layer sensitivity analysis & selective-precision quantization | **Pending** | Depends on Phase 3 & 4 |
| **Phase 7** | Android deployment & on-device benchmarking | **Pending** | Blocked on physical Android device selection/provisioning |
| **Phase 8** | Robustness, thread-count experiments, runtime comparison | **Pending** | Depends on Phase 6 & 7 |
| **Phase 9** | Research report, documentation & demonstration | **Pending** | Final phase |

---

## Verified Completed Work (Phase 0)

- [x] Python 3.11.0 `.venv` created and verified (`requirements-lock.txt`, `pip check` passed).
- [x] Hardware baseline recorded in `results/hardware_info.txt` (NVIDIA GeForce RTX 2050, 4096 MiB VRAM, Driver 610.91).
- [x] `openai/whisper-tiny.en` downloaded and saved to `models/whisper-tiny-en-fp32/` via `src/download_model.py`:
  - Verified parameters: `37,760,256`
  - Verified parameter storage: `151.04 MB` (`model.safetensors`: `151,060,136` bytes)
- [x] First functional GPU smoke test completed via `src/inference.py` on `data/sample.wav`:
  - Audio duration: `4.872 s`
  - Model generation latency: `2.044 s`
  - RTF: `0.4195`
  - Precision: `torch.float32`, Device: `cuda`

## Completed Phase 1 Work

- [x] `configs/benchmark.yaml` created with locked FP32, 16 kHz mono, greedy decoding (`do_sample=False`, `num_beams=1`), seed `42`, `3` warm-ups, `5` reps, `4` CPU threads.
- [x] `scripts/prepare_librispeech.py` downloaded & MD5-verified `dev-clean.tar.gz` (`42e2234ba48799c1f50f24a7926300a1`), generating `data/manifests/dev-clean.csv` (`2694` valid, `9` excluded by duration) and `data/manifests/dev-clean-100.csv` (`100` samples, `40` speakers, `766.96 s`).
- [x] `src/asr_engine.py`, `eval/metrics.py`, `eval/memory.py`, and `eval/benchmark_fp32.py` implemented and verified.
- [x] `tests/` (`11` unit tests + `1` integration test) all passing.
- [x] Verified FP32 benchmarks saved under `results/fp32/`:
  - 5-sample CUDA (`cuda_20261204T180028Z`): WER `4.58%`, `inf_RTF=0.0704`, `e2e_RTF=0.0735`, Peak CUDA `191.73 MB`
  - 5-sample CPU (`cpu_20261204T180124Z`): WER `4.58%`, `inf_RTF=0.1628`, `e2e_RTF=0.1651`, Peak sampled RSS `969.60 MB`
  - 100-sample CUDA (`cuda_20261204T180247Z`): WER `6.17%` (`S=102, D=7, I=23`), `inf_RTF=0.0759`, `e2e_RTF=0.0798`, Peak CUDA `191.73 MB`

## Pending Work (Next: Phase 2 & Remaining Baselines)

- [ ] Optional: Run 100-sample CPU accuracy baseline (`eval/benchmark_fp32.py --device cpu --limit 100 --mode accuracy`).
- [ ] Phase 2: Export `models/whisper-tiny-en-fp32/` to ONNX via `optimum-onnx` and validate encoder/decoder + KV-cache parity against these FP32 baselines.
- [ ] Finalize physical Android device selection to lock mobile memory/latency/energy budgets before Phase 7.

## Known Risks & Blockers

1. **Physical Android Device Not Yet Selected**: Provisional device budgets (`<= 60 MB`, `<= 300 MB` RAM, `RTF < 1.0`) cannot be finalized until the target Android handset (SoC, RAM, Android API level) is confirmed.
2. **Smoke-Test Limitations (`src/inference.py`)**: Current script lacks warm-up runs, repeated measurements, peak memory tracking, end-to-end vs. inference-only breakdown, locked decoding hyperparameters, and text normalization (documented for Phase 1 replacement; smoke test kept intact).
3. **Secondary Runtime Dependency Conflicts**: `requirements-lock.txt` uses `numpy==2.2.6`, `protobuf==7.36.2`, and `torch==2.11.0+cu128`. Installing LiteRT/TFLite (`ai-edge-litert`, `onnx2tf`, `tensorflow`) or `executorch` in `.venv` may cause version conflicts; Phase 5 should use a dedicated isolated environment if needed.
4. **ONNX Runtime CPU-Only in `.venv`**: `onnxruntime==1.32.0` is installed (CPU execution provider). PC ONNX benchmarks will run on CPU unless `onnxruntime-gpu` is evaluated separately, which is actually aligned with mobile CPU targeting.
