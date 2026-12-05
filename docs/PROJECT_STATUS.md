# Project Status Tracker

Last Updated: 2026-12-05

## Summary

| Phase | Title | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Environment setup & functional inference | **Completed** | `.venv` verified; FP32 model downloaded; CUDA smoke test passed |
| **Foundation** | Project documentation & repo hygiene | **In Progress** | Creating `README.md`, `docs/*`, `AGENTS.md`, `.gitignore` |
| **Phase 1** | Reproducible FP32 baseline & dataset prep | **Dev Complete** | Pipeline, tests, `dev-clean` manifests, 5-sample CPU/CUDA & 100-sample CUDA verified; full `test-*` & Android FP32 baselines pending |
| **Phase 2** | ONNX export, encoder/decoder validation & early Android check | **PC Complete** | Exported IR 8/Opset 18 graphs, 0.0000 pp WER diff on 100-sample CPU, mobile CPU EP recommended; real phone execution pending |
| **Phase 3** | FP16 conversion & dynamic INT8 quantization | **PC Complete** | Compact FP32 (`156.83 MB`, `6.17%`), FP16-storage (`217.93 MB`, `6.17%`), DynINT8 per-channel (`127.74 MB`, `6.21%`, `0.0921` RTF) |
| **Phase 4** | Static INT8 quantization with calibration data | **PC Complete** | Disjoint `train-clean-100` manifests (`50/100/200/500`); `MinMax` `50/100/200` + `Conv` evaluated (`0.0687` RTF, `107%–151%` WER due to static attention/GELU clipping); `Percentile` incompatible with variable-length KV-cache |
| **Phase 5** | Secondary mobile runtime conversion & validation | **Pending (Next)** | Intentionally reordered after Phase 6; requires isolated env for LiteRT/ExecuTorch |
| **Phase 6** | Layer sensitivity, selective-precision & embedding compression | **PC Complete** | Static failure isolated to Encoder FFN/layer3; `Sel StatEnc(NoFFN)` `5.61%` WER; `DynINT8+EmbedINT8` **`68.21 MB`, `6.31%` WER, `0.0682` RTF** |
| **Phase 7A** | Native Android app (`EdgeASR`) & first physical inference | **Completed (Preliminary)** | Physical SM-A156E (`Android 16`, `arm64-v8a`) offline inference verified on `sample.wav` (FP32 `1095 ms`, INT8 `716 ms`); provenance in `results/mobile/smoke_tests/phase7a_sm_a156e_preliminary.json` |
| **Phase 7B** | Full 4-tab `EdgeASR` app & mobile benchmark suite | **App Built / Device Run Pending** | 4-tab Material 3 UI, mic + SAF WAV, 9 models, `dev_clean_15` WER, parity check, 20 ms PSS/RSS & `BatteryManager` profilers, JSON/CSV export; APK built (`338,996,911` bytes); formal SM-A156E benchmark pending USB connection |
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

## Completed Phase 2 Work (PC)

- [x] Complete 100-sample PyTorch FP32 CPU reference (`cpu_20261204T180952Z`): WER `6.17%`, `inf_RTF=0.1693`, `e2e_RTF=0.1732`, Peak sampled RSS `972.08 MB`.
- [x] Exported `models/whisper-tiny-en-onnx-fp32/` (`encoder_model.onnx` `32.88 MB`, `decoder_model.onnx` `198.00 MB`, `decoder_with_past_model.onnx` `193.26 MB`; `429.64 MB` total) via `export/export_onnx.py`.
- [x] Graph inspection (`export/inspect_onnx.py`) and mobile usability check passed (`IR=8`, `opset=18`, `ai.onnx` only, CPU EP recommended).
- [x] Numerical & transcription parity (`export/validate_onnx.py`): encoder `max_abs_diff=2.62e-5`, decoder logits `max_abs_diff=5.34e-5`, exact `sample.wav` transcription match.
- [x] 100-sample ONNX CPU accuracy (`cpu_20261204T181939Z`): WER `6.17%` (`0.0000 pp` diff), `inf_RTF=0.2233`, Peak sampled RSS `1551.09 MB`.
- [x] 5-sample ONNX CPU performance (`cpu_20261204T181704Z`): `inf_RTF=0.3515`, `inf_median=2.9756 s`.
- [x] Comparison generated: `results/onnx_fp32/comparison_pt_vs_onnx_cpu.{json,csv}`.

## Completed Phase 3 Work (PC)

- [x] Weight duplication analysis (`export/analyze_weights.py`): `193.15 MB` (`45.57%`) cross-graph duplication + `79.66 MB` tied embed/LM-head transpose.
- [x] Compact FP32 (`models/whisper-tiny-en-onnx-fp32-compact/`): `156.83 MB` (`-63.50%`), `6.17%` WER, `inf_RTF=0.1510`.
- [x] ORT speed diagnosis (`eval/diagnose_ort_perf.py`): `session.intra_op.allow_spinning=0` eliminated multi-session spin contention (`3.29x` speedup on compact FP32 at 4 threads).
- [x] FP16 conversion (`quant/fp16.py`): `217.93 MB` (unmerged; `If` subgraph limitation documented), `6.17%` WER, `inf_RTF=0.1106`.
- [x] Dynamic INT8 (`quant/dynamic_int8.py`): quantized separate graphs then merged (`per-channel`: `127.74 MB`, `6.21%` WER / `+0.05 pp`, `inf_RTF=0.0921`, `inf_median=0.7658 s`).
- [x] Charts and comparison reports generated in `results/phase3/`. All 19 unit tests + 6 integration tests passing.

## Completed Phase 4 Work (PC)

- [x] `scripts/prepare_calibration.py`: prepared disjoint nested `train-clean-100` manifests (`50`, `100`, `200`, `500` utterances, `seed=42`).
- [x] `quant/calibration_reader.py` & `quant/static_int8.py`: zero-disk streaming calibration + QDQ quantization + `merge_decoders`.
- [x] Identified `QInt8` symmetric activation collapse (`247.33%` WER) -> `QUInt8` asymmetric fix (`sample.wav` restored).
- [x] Identified ORT `HistogramCalibrator` (`Percentile`/`Entropy`) incompatibility with variable-length KV-cache tensors (`inhomogeneous shape` + `bad allocation`).
- [x] Benchmarked `MinMax` `50` (`150.75%` WER, `0.0681` RTF), `100` (`124.39%` WER, `0.0687` RTF), `200` (`107.24%` WER, `0.0699` RTF), and `100+Conv` (`123.60%` WER, `0.1454` RTF).

## Completed Phase 6 Work (PC)

- [x] Phase 6A: Failure analysis (`eval/analyze_generation_errors.py`, `quant/analyze_sensitivity.py`) — `8%–13%` max-token hits, `10%–14%` repetition loops, `70.5%` encoder L2 error under Static `MinMax`.
- [x] Phase 6B: 7-way hybrid matrix (`eval/phase6_hybrid_sensitivity.py`) proved `StatINT8_Dec` is lossless (`7.40%` screening WER) and `StatINT8_Enc` caused `256.44%` WER.
- [x] Phase 6C: Layer sensitivity ranking (`quant/selective_int8.py`) identified encoder `FFN` (`5.75%` when excluded) and `layer_3` (`6.58%`) as most sensitive.
- [x] Phase 6D: `Selective StatEnc(NoFFN)+StatDec` achieved **`5.61%` WER** and `0.0828` RTF on `dev-clean-100`.
- [x] Phase 6E: Standard-ONNX row-wise embedding compression (`quant/embedding_compression.py`): `DynINT8+EmbedINT8` **`68.21 MB`**, **`6.31%` WER (`+0.14 pp`)**, **`0.0682` RTF (`0.5577 s`)**; `EmbedINT4` `58.25 MB` (`22.06%` WER).
- [x] Phase 6 report, 7 charts, and 40 unit + integration tests all passing.

## Pending Work (Next: Phase 5 & Phase 7)

- [ ] Phase 5: Secondary mobile runtime (LiteRT/TFLite, fallback ExecuTorch) in an isolated environment.
- [ ] Phase 7: Physical Android deployment & benchmarking of `DynINT8+EmbedINT8` (`68.21 MB`) and `Selective StatEnc(NoFFN)+StatDec`.

## Known Risks & Blockers

1. **Physical Android Device Not Yet Selected**: Provisional device budgets (`<= 60 MB`, `<= 300 MB` RAM, `RTF < 1.0`) cannot be finalized until the target Android handset (SoC, RAM, Android API level) is confirmed.
2. **Smoke-Test Limitations (`src/inference.py`)**: Current script lacks warm-up runs, repeated measurements, peak memory tracking, end-to-end vs. inference-only breakdown, locked decoding hyperparameters, and text normalization (documented for Phase 1 replacement; smoke test kept intact).
3. **Secondary Runtime Dependency Conflicts**: `requirements-lock.txt` uses `numpy==2.2.6`, `protobuf==7.36.2`, and `torch==2.11.0+cu128`. Installing LiteRT/TFLite (`ai-edge-litert`, `onnx2tf`, `tensorflow`) or `executorch` in `.venv` may cause version conflicts; Phase 5 should use a dedicated isolated environment if needed.
4. **ONNX Runtime CPU-Only in `.venv`**: `onnxruntime==1.32.0` is installed (CPU execution provider). PC ONNX benchmarks will run on CPU unless `onnxruntime-gpu` is evaluated separately, which is actually aligned with mobile CPU targeting.
