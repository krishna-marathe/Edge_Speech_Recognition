# Android Deployment & Compatibility Plan

## 1. Target Device & Local Toolchain Audit

- **Target Device Spec**: Android smartphone with `8 GB RAM` and `128 GB` storage (exact SoC, Android API level, and ABI pending confirmation).
- **Development Machine Audit (2026-12-04)**:
  - `java` / `javac`: Installed (`C:\Program Files\Common Files\Oracle\Java\javapath\`)
  - `adb`: Installed (`C:\Users\marat\AppData\Local\Android\Sdk\platform-tools\adb.exe`) — **no physical Android device attached** (`adb devices` empty)
  - `gradle` / `sdkmanager`: Not on `PATH`
  - `ANDROID_HOME` / `ANDROID_SDK_ROOT`: Unset
- **Phase 7A Native App (`mobile/`)**: Implemented `EdgeASR` (`com.edgeasr.app`) with Kotlin `WavReader`, `WhisperPreprocessor`, `WhisperOnnxEngine`, `WhisperTokenizer`, and `MainActivity` using `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`. See [ANDROID_SETUP.md](ANDROID_SETUP.md), [ANDROID_IMPLEMENTATION.md](ANDROID_IMPLEMENTATION.md), and [ANDROID_SMOKE_TEST.md](ANDROID_SMOKE_TEST.md).

## 2. Early ONNX Runtime Mobile Usability Findings

Ran `python -m onnxruntime.tools.check_onnx_model_mobile_usability` on all three FP32 graphs:
- **IR & Opset**: `IR=8`, `opset=18`, standard `ai.onnx` domain only.
- **NNAPI Assessment**: **Not recommended** (`"Model should perform well with NNAPI as is: NO"`). Dynamic sequence shapes (`270` nodes in decoder, `147` in encoder) and ops such as `LayerNormalization`, `Erf`, `Range`, `Tile`, `Where`, `IsNaN`, `LessOrEqual` cause `13–32` graph partitions covering only `14.7%–21.3%` of nodes dynamically.
- **Recommended Execution Provider**: **CPU Execution Provider** (`"For optimal performance the model should be used with the CPU EP."`).
- **Target Android Dependency**: `com.microsoft.onnxruntime:onnxruntime-android` (versions `>= 1.16` support IR 8 / Opset 18; align with modern `1.19+` / `1.20+` AAR).
- **Target ABI**: `arm64-v8a` (standard 64-bit ARM for 8 GB RAM Android phones; verify via `adb shell getprop ro.product.cpu.abi`).

## 3. Mobile Architecture Plan (`mobile/`)

1. **Offline Asset Packaging**: Bundle quantized ONNX models + `vocab.json` / `merges.txt` / `normalizer.json` in `assets/` (or app-private `filesDir` copied on first launch for `OrtSession` file-path loading without duplicating APK memory).
2. **Audio Preprocessing (Kotlin)**: Capture 16 kHz mono PCM16 via `AudioRecord` (or load 16 kHz WAV test fixtures), convert to `float32` in `[-1.0, 1.0]`, and compute Whisper's 80-bin log-Mel spectrogram (`n_fft=400`, `hop_length=160`, `3000` frames) in Kotlin/JNI matching `preprocessor_config.json`.
3. **Encoder-Decoder Inference + KV-Cache**:
   - Run `encoder_model` once on `[1, 80, 3000]` → `encoder_hidden_states [1, 1500, 384]`.
   - Step 0: Run `decoder_model` with `[50257, 50362]` (`<|startoftranscript|>`, `<|notimestamps|>`) + `encoder_hidden_states` → initial `logits` + `present.*` KV tensors.
   - Steps `1..N`: Loop `decoder_with_past_model` feeding greedy `argmax` token + `past_key_values.*` (note: encoder cross-attention KVs are static across decoding steps and can be reused directly) until `eos_token_id` (`50256`) or `max_new_tokens`.
4. **Tokenizer**: Lightweight Kotlin BPE decoder using `vocab.json` + `merges.txt` + `suppress_tokens` / `begin_suppress_tokens` masks from `generation_config.json`.
5. **Memory & Threading Risks**:
   - **Phase 6 Android Shortlist (`CPUExecutionProvider`, standard `ai.onnx` opset 18)**:
     1. **`DynINT8 + EmbedINT8` (`68.21 MB`, `6.31%` WER, `0.0682` RTF)** — primary mobile candidate (best size/speed/accuracy balance).
     2. **`DynINT8 + EmbedFP16` (`87.91 MB`, `6.21%` WER, `0.0734` RTF)** — zero-degradation fallback.
     3. **`Selective StatEnc(NoFFN) + StatDec` (`5.61%` WER, `0.0828` RTF)** — selective static QDQ candidate.
     4. **`ONNX FP32 Compact` (`156.83 MB`, `6.17%` WER, `0.1510` RTF)** — on-device FP32 baseline.
   - Configure `OrtSession.SessionOptions.setIntraOpNumThreads(...)` (benchmarked in Phase 8 thread-scaling tests).
