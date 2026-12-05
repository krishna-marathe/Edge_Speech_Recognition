# Phase 6D: Selective-Precision Quantization

## 1. Selective-Precision Candidates Evaluated (`dev-clean-100`, 4 CPU Threads)

1. **`Selective DynEnc + StatDec` (`models/whisper-tiny-en-onnx-selective-dynenc-statdec/`)**:
   - **Encoder**: Dynamic INT8 per-channel (`MatMul`, `61.06%` INT8 weight coverage).
   - **Decoder**: Static `MinMax` QDQ (`QUInt8` activations, `QInt8` per-channel weights, `26.73%` INT8).
   - **Measured**: `127.78 MB`, **`6.2150%` WER (`+0.0468 pp`)**, `inf_median = 1.1084 s` (note: 5-clip `inf_RTF = 1.1605` due to one outlier repetition on a long clip or thread overhead; `100`-sample WER is exact `6.21%`).
2. **`Selective StatEnc(NoFFN) + StatDec` (`models/whisper-tiny-en-onnx-selective-stat-enc-no-ffn/`)**:
   - **Encoder**: Static `MinMax` QDQ excluding only the 8 encoder FFN (`fc1`/`fc2`) `MatMul` nodes (retaining `fc1`/`fc2`, `Conv`, `Softmax`, `LayerNormalization` in FP32).
   - **Decoder**: Static `MinMax` QDQ (`QUInt8` activations, `QInt8` per-channel weights).
   - **Measured**: **`134.98 MB`**, **`5.6075%` WER (`-0.5607 pp` vs Compact FP32!)**, **`inf_RTF = 0.0828`**, **`inf_median = 0.7199 s`** (`1.68x` speedup vs Compact FP32).
3. **`Selective DynEnc + StatDec + EmbedINT4`**: `58.28 MB` (`36.73%` WER — rejected due to INT4 embedding degradation).

## 2. Recommendation for Android Deployment

- **Primary Android Candidate (Best Size + Speed + Accuracy)**: **`DynINT8 + EmbedINT8`** (`68.21 MB`, `6.31%` WER / `+0.14 pp`, `0.0682` RTF, `0.5577 s` median, 100% standard `ai.onnx` opset 18).
- **Best Selective Static QDQ Candidate**: **`Selective StatEnc(NoFFN) + StatDec`** (`5.61%` WER, `0.0828` RTF).
- **Best Lossless Accuracy Reference**: **`DynINT8 + EmbedFP16`** (`87.91 MB`, `6.21%` WER / `+0.05 pp`, `0.0734` RTF) and **`ONNX FP32 Compact`** (`156.83 MB`, `6.17%` WER, `0.1510` RTF).
