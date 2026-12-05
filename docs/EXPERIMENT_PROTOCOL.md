# Experiment & Benchmarking Protocol

This protocol defines the mandatory experimental controls required for fair, reproducible evaluation across all models, quantization schemes, and runtimes.

## 1. Dataset & Split Separation

Strict separation prevents calibration leakage and overfitting to test sets:

| Purpose | Dataset / Source | Rule |
| :--- | :--- | :--- |
| **Calibration** | `LibriSpeech train-clean-100` (fixed subset, e.g., 100–300 utterances, fixed seed) | Used **only** for Static INT8 activation range calibration. Sample IDs saved in `data/manifests/`. |
| **Development & Tuning** | `LibriSpeech dev-clean` | Used for ONNX parity checks, quantization scheme selection, and layer sensitivity analysis. |
| **Final Clean/Challenging Eval** | `LibriSpeech test-clean` & `test-other` | Run **only** after quantization configurations and selective-precision rules are frozen. |
| **Robustness Eval** | Controlled noisy speech (synthetic SNR sweep, e.g., 20/10/5/0 dB) & licensed accented speech | Evaluates quantization degradation under acoustic shift. |

## 2. Preprocessing & Decoding Invariance

All baselines and quantized variants must use identical:
- **Audio format**: 16,000 Hz, mono, `float32` normalized to `[-1.0, 1.0]`.
- **Feature extraction**: Whisper 80-bin log-Mel spectrogram (30-second window / 3000 frames) matching `models/whisper-tiny-en-fp32/preprocessor_config.json`.
- **Decoding settings**: Deterministic greedy decoding (`do_sample=False`, `num_beams=1`, fixed `max_new_tokens`, no temperature fallback randomness). Exact config must be saved in `configs/`.

## 3. Accuracy & Text Normalization (WER)

- Use `jiwer` (`4.0.0`) with an identical text normalization pipeline applied to **both** reference transcripts and model hypotheses:
  - Lowercasing, punctuation removal, whitespace collapsing, and standardized English number/contraction normalization (e.g., Whisper English text normalizer or documented `jiwer` transform).
- **Whisper English Normalizer Note**: `EnglishTextNormalizer` converts English number words to digits (e.g., `"twenty-one"` -> `"21"`), and `normalizer.json` from `models/whisper-tiny-en-fp32/` is loaded consistently for both references and predictions.
- **Generation Diagnostics**: Starting in Phase 6, all accuracy summaries also report `mean_generated_tokens`, `ms_per_generated_token`, `max_token_limit_hits`, and `repetition_failure_count` so premature termination or repetition loops cannot distort latency comparisons. In Phase 7B (`EdgeASR` Android), token counts are reported separately as `promptTokens` (2), `generatedContentTokens`, `eosTokens` (1), and `totalSequenceTokens` so Android counts align 1:1 with Python `generate()`.
  - Absolute WER delta (`WER_quantized - WER_fp32` in percentage points)
  - Relative WER change (%)

## 4. Latency & Real-Time Factor (RTF)

- **Warm-up & Repeats**: Run at least `3–5` un-timed warm-up iterations before recording `N >= 10` timed iterations (or full dataset pass with warm-up). Report **median**, **mean**, and **p95**.
- **CUDA Timing**: Call `torch.cuda.synchronize()` immediately before starting and stopping `time.perf_counter()`.
- **Separate Breakdowns**:
  1. **Inference-only latency**: Model forward/autoregressive generation only.
  2. **End-to-end latency**: Audio load + resampling + log-Mel feature extraction + inference + token decoding.
- **Real-Time Factor**:
  $$\text{RTF} = \frac{\text{Latency (s)}}{\text{Audio Duration (s)}}$$
  Values `< 1.0` indicate faster-than-real-time execution.
- **CPU Thread Control**: Explicitly set and log `OMP_NUM_THREADS` / `intra_op_num_threads` / `inter_op_num_threads` for all PC CPU and Android benchmarks.

## 5. Model Size & Memory Measurement

- **Serialized Model Size**: Report actual on-disk byte size (in decimal MB, `bytes / 1e6`, and optionally MiB) of **all** files required for inference (encoder, decoder, external `.onnx.data` weights, quantization metadata, tokenizer/vocab).
- **Compression Ratio**:
  $$\text{Compression Ratio} = \frac{\text{Baseline FP32 Disk Size}}{\text{Quantized Model Disk Size}}$$
- **Peak Memory**:
  - **PC CUDA**: `torch.cuda.reset_peak_memory_stats()` + `torch.cuda.max_memory_allocated()` and process RSS via `psutil`.
  - **PC CPU**: Peak process RSS (`psutil.Process().memory_info().rss`) measured across the benchmark run.
  - **Android**: Peak application PSS / RSS via Android `Debug.MemoryInfo` / `dumpsys meminfo`.

## 6. Energy Consumption (Android Physical Device)

- Measure on a physical Android device under controlled screen brightness, airplane/offline mode, and fixed CPU thread count.
- Record battery drain / current-voltage power draw via Android `BatteryManager` (`BATTERY_PROPERTY_ENERGY_COUNTER` / `BATTERY_PROPERTY_CURRENT_NOW`) or `dumpsys batterystats` over a sustained batch of utterances, comparing FP32/FP16 vs. INT8.

## 7. Provenance & Integrity

Every benchmark output in `results/` must record:
- Timestamp, Git commit (once initialized), hardware info, OS, Python & package versions
- Model path, quantization config, thread count, random seed
- Dataset split name and exact sample count / manifest hash
- Never fabricate, smooth, or extrapolate missing measurements; report failures and unsupported ops explicitly.
