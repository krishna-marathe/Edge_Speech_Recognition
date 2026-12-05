# Mobile Benchmarking Guide (EdgeASR — Phase 7B)

## 1. Overview
`EdgeASR` (`com.edgeasr.app`) embeds a reproducible on-device benchmarking harness (`MobileBenchmarkRunner.kt`) running directly on physical Android hardware (`SM-A156E`, MediaTek Dimensity 6100+, Android 16, `arm64-v8a`, ONNX Runtime Android `1.32.0`).

All benchmarks run **100% offline** (no `INTERNET` permission in `AndroidManifest.xml`).

## 2. Staged Model Variants (9 Total)
- **Bundled in APK (`assets/models/`)**:
  1. `dyn_int8_embed_int8` — Dynamic INT8 + INT8 Embeddings (`64.35 MB`, `merged` decoder, primary candidate)
  2. `fp32_compact` — Compact FP32 ONNX (`152.97 MB`, `merged` decoder, baseline)
- **External (`data/android_staged_models/` on PC, pushed via ADB to `/sdcard/Android/data/com.edgeasr.app/files/models/<id>/`)**:
  3. `dyn_int8_embed_fp16` (`84.06 MB`, `merged`)
  4. `dyn_int8_perchannel` (`123.89 MB`, `merged`)
  5. `dyn_int8_pertensor` (`123.48 MB`, `merged`)
  6. `selective_stat_noffn` (`138.04 MB`, `merged`)
  7. `fp16_storage` (`214.07 MB`, `separate` decoder + `decoder_with_past_model.onnx`)
  8. `static_int8_minmax100` (`123.93 MB`, `merged`, marked `experimental`)
  9. `dyn_int8_embed_int4` (`54.39 MB`, `merged`, marked `experimental`)

### Pushing External Models via ADB
```powershell
adb shell mkdir -p /sdcard/Android/data/com.edgeasr.app/files/models
adb push data/android_staged_models/<model_id> /sdcard/Android/data/com.edgeasr.app/files/models/
```
Then tap **Reload Models** in the `About` tab (or restart the app).

## 3. Formal Benchmark Protocol
Inside the **Benchmark** tab:
1. Select **Model**, **Dataset** (`sample.wav` or `dev_clean_15` — 15 LibriSpeech `dev-clean` clips), **Warmups** (`1` default), **Repetitions** (`3` default), and **CPU Threads** (`1`, `2`, `4`, `8`).
2. Tap **Run Benchmark**.
3. The runner records:
   - **Cold session load** (`coldLoadMs`)
   - **Preprocessing** (`preprocessMs`)
   - **Encoder latency** (`encoderMs`)
   - **Decoder step-0 (uncached)** (`decoderStep0Ms`) vs **cached KV steps** (`decoderCachedMs`)
   - **Inference-only latency & RTF** (`inferenceMs`, `inferenceRtf = inferenceMs / (durationS * 1000)`)
   - **End-to-end latency & RTF** (`endToEndMs`, `endToEndRtf`)
   - **Token counts**: `promptTokens` (2), `generatedContentTokens` (e.g., 10 on `sample.wav`), `eosTokens` (1), `totalSequenceTokens` (13)
   - **Corpus WER** (`WerEvaluator.kt`: `S`, `D`, `I`, `N`, corpus `WER %`) when running `dev_clean_15`
   - **Memory samples** (`MemoryProfiler.kt` at 20 ms intervals: Total PSS, Native Heap PSS, Java Heap PSS, `/proc/self/statm` RSS)

## 4. Native Numerical Parity Check
In the **About** tab, tap **Run Native Parity Check** to validate `WhisperAudioPreprocessor` and `WhisperOnnxEngine` against Python-exported `assets/fixtures/sample_parity/` (`input_features.f32`, `encoder_hidden_states.f32`, `decoder_step0_logits.f32`) and verify greedy token IDs match `[35941, 4430, 318, 25449, 262, 2003, 286, 5175, 14492, 13]`.

## 5. Exported Results
Every completed run writes structured artifacts to `/sdcard/Android/data/com.edgeasr.app/files/results/<timestamp>/`:
- `summary.json`
- `predictions.csv`
- `performance_reps.csv`
- `memory_samples.csv`

Pull results back to PC via:
```powershell
adb pull /sdcard/Android/data/com.edgeasr.app/files/results results/mobile/
```
