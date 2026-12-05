# EdgeASR Native Android Implementation Architecture

## 1. Project Structure (`mobile/`)

- `app/build.gradle.kts`: `com.edgeasr.app`, `minSdk 26`, `compileSdk 35`, `targetSdk 35`, `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`, `noCompress` on `.onnx`, `.f32`, `.wav`, `.json`, `.txt`.
- `WavReader.kt`: Parses RIFF/WAV PCM16 / IEEE float32, downmixes to mono float32 in `[-1.0, 1.0]`, and resamples to 16 kHz.
- `WhisperPreprocessor.kt`: Pads/truncates to `480,000` samples (`30 s`), reflect-pads `200` samples, computes `n_fft=400` / `hop=160` periodic Hann STFT (`3000` frames), applies the exact staged Transformers `mel_filters_201x80.f32` matrix, and normalizes log-Mel `(clamp(log10(mel), max-8) + 4) / 4` -> `[1, 80, 3000]`.
- `WhisperOnnxEngine.kt`:
  - Extracts bundled `assets/models/<id>/` lazily to `context.filesDir/models/<id>/` and discovers external ADB-pushed models in `getExternalFilesDir(null)/models/<id>/`.
  - Supports both `merged` (`decoder_model_merged.onnx` with `use_cache_branch`) and `separate` (`fp16_storage`: `decoder_model.onnx` + `decoder_with_past_model.onnx`) decoder layouts across all 9 staged model variants.
  - Configures `CPUExecutionProvider`, configurable `intraOpNumThreads` (`1`, `2`, `4`, `8`), `interOpNumThreads=1`, `SEQUENTIAL`, `ALL_OPT`, `session.intra_op.allow_spinning=0`.
  - Reports separate token counts (`promptTokens`, `generatedContentTokens`, `eosTokens`, `totalSequenceTokens`) and step-level timings (`coldLoadMs`, `preprocessMs`, `encoderMs`, `decoderStep0Ms`, `decoderCachedMs`, `inferenceMs`, `endToEndMs`).
  - Includes `runNativeParityCheck()` validating `WhisperAudioPreprocessor` and `WhisperOnnxEngine` against Python-exported `assets/fixtures/sample_parity/*.f32`.
- `WhisperTokenizer.kt`: Byte-level BPE decoder using `vocab.json` + `added_tokens.json` with inverse GPT-2 byte-to-Unicode mapping and UTF-8 decoding.
- `AudioRecorder.kt`: 16 kHz mono PCM16 `AudioRecord` capture (30 s cap) with runtime `RECORD_AUDIO` permission.
- `MemoryProfiler.kt` & `EnergyProfiler.kt`: 20 ms PSS/RSS/heap sampling and `BatteryManager` current/voltage/energy telemetry with automatic charging/unsupported warnings.
- `WerEvaluator.kt` & `ResultExporter.kt`: Corpus-level S/D/I WER calculation (`dev_clean_15`) and structured export (`summary.json`, `predictions.csv`, `performance_reps.csv`, `memory_samples.csv`).
- `MobileBenchmarkRunner.kt`: Formal warm-up + repetition benchmark orchestration with cancellation support.
- `MainActivity.kt`: 4-tab Material 3 UI (`Transcribe`, `Benchmark`, `Compare`, `About`) with `enableEdgeToEdge()` system bar inset handling, SAF WAV import, and Clipboard copy.
