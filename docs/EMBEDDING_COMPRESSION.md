# Phase 6E: Embedding Compression

## 1. Bottleneck Analysis

In `models/whisper-tiny-en-onnx-int8-perchannel/decoder_model_merged.onnx`, `model.decoder.embed_tokens.weight_merged_0` (`[51864, 384]`, `79,663,104` bytes) is consumed solely by two `Gather` nodes (`If#0.then_branch` and `If#0.else_branch`). Because `quantize_dynamic` and `quantize_static` only quantize `MatMul`/`Gemm`, this `79.66 MB` table remained in FP32 (`62.4%` of the `127.74 MB` package).

## 2. Standard-ONNX Row-Wise Compression (`quant/embedding_compression.py`)

All three methods use **100% standard `ai.onnx` opset 18** operators (zero `com.microsoft` custom ops, avoiding `onnx_ir` dependency gaps) and dequantize **only the selected `[B, T, 384]` rows** per step:
1. **`embed_fp16`**: `FLOAT16` table (`39.83 MB`) -> `Gather` -> `Cast(to=FLOAT)`. `RMSE = 0.000000`.
2. **`embed_int8`**: Symmetric per-row `INT8` (`19.92 MB`) + per-row `FLOAT` scales (`0.21 MB`) -> `Gather` -> `Cast(to=FLOAT)` -> `Mul(scales)`. `RMSE = 0.000704`.
3. **`embed_int4`**: Symmetric per-row `INT4` packed 2/byte into `UINT8` `[51864, 192]` (`9.96 MB`) + `FLOAT` scales (`0.21 MB`) -> `Gather` -> `Mod`/`Div`/`Sub(8)`/`Mul`. `RMSE = 0.009788`.

## 3. Measured Impact on `dev-clean-100` (4 CPU Threads)

| Model | Complete Size (MB) | Embedding Bytes | WER (%) | ΔWER vs FP32 (pp) | 5-Clip Inf RTF | Inf Median (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DynINT8 PerChannel` (FP32 embed) | `127.74` | `79.66 MB` | `6.2150%` | `+0.0468` | `0.0921` | `0.7658` |
| **`DynINT8 + EmbedFP16`** | `87.91` | `39.83 MB` | **`6.2150%`** | **`+0.0468`** | `0.0734` | `0.6302` |
| **`DynINT8 + EmbedINT8`** | **`68.21`** | `20.12 MB` | **`6.3084%`** | **`+0.1402`** | **`0.0682`** | **`0.5577`** |
| `DynINT8 + EmbedINT4` | **`58.25`** | `10.17 MB` | `22.0561%` | `+15.8879` | `0.0706` | `0.5545` |

**Finding**: `EmbedINT4` crosses below `60 MB` (`58.25 MB`) but incurs `+15.89 pp` WER degradation. **`DynINT8 + EmbedINT8` (`68.21 MB`, `6.31%` WER, `0.0682` RTF)** is the smallest accuracy-preserving model (`+0.14 pp`, `2.17x` faster than Compact FP32). The remaining `8.21 MB` above `60 MB` is structural (`19.9 MB` LM head `MatMulInteger` + `20.1 MB` INT8 `embed_tokens` + `11.6 MB` encoder + `10.9 MB` decoder body + `5.5 MB` required tokenizer/config files).
