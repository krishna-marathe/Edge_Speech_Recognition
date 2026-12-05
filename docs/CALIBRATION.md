# Phase 4: Calibration Pipeline & Dataset Provenance

## 1. Disjoint Calibration Dataset (`scripts/prepare_calibration.py`)

- **Source**: `openslr/librispeech_asr` (`config=clean`, `split=train.100`) streamed via `datasets==4.4.1` with `Audio(decode=False)` (avoiding `torchcodec`/FFmpeg and avoiding downloading the full 6.3 GB archive) under strict `certifi` TLS verification.
- **Split Separation**: Verified 0 overlap against `data/manifests/dev-clean.csv` (`assert_disjoint_splits`).
- **Deterministic Nested Subsets (`seed=42`, `max_per_speaker=8`)**:
  - `data/manifests/calibration-50.csv`: `50` utterances, `18` speakers, `642.10 s`
  - `data/manifests/calibration-100.csv`: `100` utterances, `19` speakers, `1,299.53 s`
  - `data/manifests/calibration-200.csv`: `200` utterances, `26` speakers, `2,624.60 s`
  - `data/manifests/calibration-500.csv`: `500` utterances, `63` speakers, `6,356.70 s`
  - Metadata & SHA-256 hashes recorded in `results/phase4/calibration_manifest_metadata.json`.

## 2. Streaming Whisper Calibration Readers (`quant/calibration_reader.py`)

To avoid storing ~38 GB of intermediate FP32 KV-cache tensors on disk, `WhisperStreamingCalibrationReader` streams one utterance at a time in memory:
1. **Encoder**: 16 kHz mono SoundFile audio -> `WhisperProcessor` -> `input_features` (`[1, 80, 3000]` `float32`).
2. **Initial Decoder**: Runs FP32 `encoder_model.onnx` -> `input_ids` (`[[50257, 50362]]` `int64`) + `encoder_hidden_states` (`[1, 1500, 384]` `float32`).
3. **Cached Decoder (`decoder_with_past_model.onnx`)**: Runs actual autoregressive greedy FP32 decoding and samples up to `4` evenly-spaced steps per utterance (spanning early, middle, and late decoding positions and variable `past_decoder_sequence_length` values).
   - `50` utterances -> `50` encoder, `50` decoder, `199` cached decoder records (`pos 0..64`).
   - `100` utterances -> `100` encoder, `100` decoder, `397` cached decoder records (`pos 0..76`).
   - `200` utterances -> `200` encoder, `200` decoder, `797` cached decoder records (`pos 0..76`).
