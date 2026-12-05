# EdgeASR Android User Guide (Phase 7B)

## 1. Four-Tab Interface
`EdgeASR` uses a Material 3 light/dark adaptive layout with edge-to-edge system bar insets and 4 bottom navigation tabs:

1. **Transcribe**
   - Select any installed model (`dyn_int8_embed_int8`, `fp32_compact`, or external ADB-pushed models).
   - Choose CPU thread count (`1`, `2`, `4`, `8`).
   - Input options:
     - **Sample Audio**: Run bundled `sample.wav` (`4.872 s`).
     - **Record Mic**: Capture 16 kHz mono PCM16 audio via `AudioRecord` (up to 30 s, requests `RECORD_AUDIO` permission at runtime).
     - **Import WAV**: Pick any local `.wav` file via Android's Storage Access Framework (`OpenDocument`).
   - Displays transcription text, **Copy** button, latency breakdown (load, preprocess, encoder, step-0, cached steps, inference, end-to-end, RTF), and token count breakdown (`prompt`, `content`, `EOS`, `total`).

2. **Benchmark**
   - Configure model, dataset (`sample.wav` or `dev_clean_15`), warm-ups, repetitions, and threads.
   - Displays live progress, **Cancel** button, corpus WER (when `dev_clean_15` is used), latency summary, peak PSS/RSS/heap memory, energy/battery warnings, and the exported `results/<timestamp>/` directory path.

3. **Compare**
   - Side-by-side table of all 9 staged model variants showing bundle status, decoder layout, on-disk size (MB), PC reference `dev-clean` WER & RTF, and any on-device benchmark results recorded during the session.

4. **About**
   - Device hardware summary (`Build.MODEL`, SoC, ABI, Android version, RAM), runtime (`ONNX Runtime Android 1.32.0`), offline status (`INTERNET` permission absent), **Reload Models** button for external ADB-pushed models, and **Run Native Parity Check** button.
