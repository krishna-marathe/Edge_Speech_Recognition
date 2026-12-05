# EdgeASR Native Android Implementation Architecture

## 1. Project Structure (`mobile/`)

- `app/build.gradle.kts`: `com.edgeasr.app`, `minSdk 26`, `compileSdk 35`, `targetSdk 35`, `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`, `noCompress` on `.onnx`, `.f32`, `.wav`, `.json`, `.txt`.
- `WavReader.kt`: Parses RIFF/WAV PCM16 / IEEE float32, downmixes to mono float32 in `[-1.0, 1.0]`, and resamples to 16 kHz.
- `WhisperPreprocessor.kt`: Pads/truncates to `480,000` samples (`30 s`), reflect-pads `200` samples, computes `n_fft=400` / `hop=160` periodic Hann STFT (`3000` frames), applies the exact staged Transformers `mel_filters_201x80.f32` matrix, and normalizes log-Mel `(clamp(log10(mel), max-8) + 4) / 4` -> `[1, 80, 3000]`.
- `WhisperOnnxEngine.kt`:
  - Extracts staged model files lazily to `context.filesDir/models/<id>/` and loads `OrtSession` from file paths (no large Java byte arrays).
  - Configures `CPUExecutionProvider`, `intraOpNumThreads=4`, `interOpNumThreads=1`, `SEQUENTIAL`, `ALL_OPT`, `session.intra_op.allow_spinning=0`.
  - Runs `encoder_model.onnx` once, then loops `decoder_model_merged.onnx` with `use_cache_branch=false` on step 0 and `use_cache_branch=true` on steps `1..N`, preserving encoder cross-attention KVs and updating decoder self-attention KVs while closing intermediate native `OnnxTensor`/`OrtSession.Result` handles.
  - Enforces `generation_config.json` (`bos=50257`, `eos=50256`, `forced_no_timestamps=50362`, `suppress_tokens`, `begin_suppress_tokens`).
- `WhisperTokenizer.kt`: Byte-level BPE decoder using `vocab.json` + `added_tokens.json` with inverse GPT-2 byte-to-Unicode mapping and UTF-8 decoding.
- `MainActivity.kt`: Off-UI-thread Kotlin Coroutine runner displaying model status, transcription, encoder/decoder/inference/e2e latencies, RTF, token count, and `Debug.MemoryInfo` (PSS, native heap, Java heap).
