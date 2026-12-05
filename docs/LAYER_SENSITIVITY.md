# Phase 6A–6C: Static Failure Investigation & Layer Sensitivity

## 1. Static INT8 Failure Mechanisms (`eval/analyze_generation_errors.py`, `quant/analyze_sensitivity.py`)

Comparing Phase 4 Static `MinMax` models against Compact FP32 and Dynamic INT8 Per-Channel on `dev-clean-100`:
- **Token-limit & Repetition Loops**: `0.0%` of Compact FP32 (`mean_toks=26.17`) and Dynamic INT8 (`mean_toks=26.08`) utterances hit `max_new_tokens=224` or entered n-gram repetition loops. In contrast, Static `MinMax-50/100/200` hit `max_new_tokens` on `13% / 11% / 8%` of utterances and entered repetition loops on `14% / 12% / 10%` (`I=2,386 / 1,790 / 1,410` insertions).
- **Numerical Divergence**: Static `MinMax-100` exhibited **`70.48%` relative L2 error** on `encoder_model.onnx` `last_hidden_state` (`0.7048` vs `0.0679` for Dynamic INT8 Per-Channel).

## 2. Encoder vs. Decoder Sensitivity Matrix (`eval/phase6_hybrid_sensitivity.py`, `n=15` Screening)

| Hybrid Configuration | Size (MB) | Screening WER (%) | Mean Tokens | Repetition Hits | Inf RTF |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `FP32_Enc + FP32_Dec` | `156.83` | `7.40%` | `30.40` | `0` | `0.0899` |
| `DynINT8_Enc + FP32_Dec` | `135.71` | `7.67%` | `30.27` | `0` | `0.0801` |
| `FP32_Enc + DynINT8_Dec` | `148.86` | `7.67%` | `30.27` | `0` | `0.0763` |
| **`StatINT8_Enc + FP32_Dec`** | `135.72` | **`256.44%`** | `74.53` | `5` | `0.1664` |
| **`FP32_Enc + StatINT8_Dec`** | `148.90` | **`7.67%`** | `30.67` | `0` | `0.0855` |
| `StatINT8_Enc + DynINT8_Dec` | `127.76` | `89.86%` | `36.67` | `1` | `0.0835` |
| **`DynINT8_Enc + StatINT8_Dec`** | `127.78` | **`7.40%`** | `30.27` | `0` | `0.854` |

**Finding**: The Static INT8 Decoder is **robust** (`7.40%–7.67%` WER, 0 repetitions). **100% of the static collapse originates in the Static INT8 Encoder**.

## 3. Fine-Grained Encoder Layer Sensitivity Ranking (`quant/selective_int8.py`, `n=15` Screening)

| Excluded Encoder Component | Excluded Nodes | Enc INT8 Coverage | Enc Rel L2 Error | Screening WER (%) | Reps |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`enc_no_ffn` (`fc1`/`fc2`)** | `8` | `9.16%` | `0.5039` | **`5.75%`** | `0` |
| **`enc_no_layer3` (final block)** | `8` | `31.40%` | `0.5020` | **`6.58%`** | `0` |
| `enc_no_layer0_3_and_act_matmul` | `20` | `15.93%` | `0.0356` | `7.40%` | `0` |
| `enc_const_only` (excl `act_matmul`) | `8` | `61.02%` | `0.4944` | `96.99%` | `2` |
| `enc_no_self_attn_proj` | `16` | `25.26%` | `0.7024` | `142.47%` | `2` |
| `enc_no_layer0` | `8` | `31.40%` | `0.5932` | `238.63%` | `4` |

**Conclusion**: Encoder FFN (`fc1`/`fc2`) and final encoder block `layer_3` are the most static-quantization-sensitive components. Excluding just the 8 encoder FFN nodes (`enc_no_ffn`) completely eliminates repetition loops and restores accuracy.
