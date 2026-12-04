"""Numerical and transcription parity validation: PyTorch FP32 CPU vs ONNX FP32 CPU."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import build_english_normalizer, normalize_text
from src.asr_engine import PyTorchWhisperEngine, load_audio_16k_mono
from src.onnx_asr_engine import ONNXWhisperEngine


def compute_array_diff_stats(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    """Compute max/mean absolute difference and relative L2 error between two arrays."""
    ref_f = np.asarray(ref, dtype=np.float64)
    cand_f = np.asarray(cand, dtype=np.float64)
    if ref_f.shape != cand_f.shape:
        raise ValueError(f"Shape mismatch: {ref_f.shape} vs {cand_f.shape}")
    abs_diff = np.abs(ref_f - cand_f)
    ref_norm = float(np.linalg.norm(ref_f))
    rel_l2 = float(np.linalg.norm(ref_f - cand_f) / ref_norm) if ref_norm > 0 else 0.0
    return {
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "rel_l2_error": rel_l2,
    }


def run_parity_validation(
    pt_model_dir: Path,
    onnx_model_dir: Path,
    audio_path: Path,
) -> dict[str, Any]:
    sample = load_audio_16k_mono(audio_path)
    processor = WhisperProcessor.from_pretrained(pt_model_dir, local_files_only=True)
    inputs = processor(sample.waveform, sampling_rate=sample.sample_rate, return_tensors="pt")
    input_features = inputs["input_features"]

    # Load PyTorch reference
    pt_model = WhisperForConditionalGeneration.from_pretrained(pt_model_dir, local_files_only=True).float().eval()

    # Load raw ORT sessions for step-by-step tensor validation
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    enc_sess = ort.InferenceSession(str(onnx_model_dir / "encoder_model.onnx"), sess_opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(onnx_model_dir / "decoder_model.onnx"), sess_opts, providers=["CPUExecutionProvider"])
    dec_past_sess = ort.InferenceSession(str(onnx_model_dir / "decoder_with_past_model.onnx"), sess_opts, providers=["CPUExecutionProvider"])

    with torch.inference_mode():
        # 1. Encoder validation
        pt_enc_out = pt_model.model.encoder(input_features=input_features).last_hidden_state.numpy()
        ort_enc_out = enc_sess.run(None, {"input_features": input_features.numpy()})[0]
        encoder_stats = compute_array_diff_stats(pt_enc_out, ort_enc_out)

        # 2. Initial decoder logits (SOT + <|notimestamps|>)
        init_ids = np.array([[50257, 50362]], dtype=np.int64)
        pt_dec_out = pt_model(
            decoder_input_ids=torch.from_numpy(init_ids),
            encoder_outputs=(torch.from_numpy(pt_enc_out),),
            use_cache=True,
        )
        pt_logits_0 = pt_dec_out.logits.numpy()
        pt_past = pt_dec_out.past_key_values

        ort_dec_outs = dec_sess.run(
            None,
            {
                "input_ids": init_ids,
                "encoder_hidden_states": ort_enc_out,
            },
        )
        ort_logits_0 = ort_dec_outs[0]
        ort_present_kvs = ort_dec_outs[1:]
        decoder_init_stats = compute_array_diff_stats(pt_logits_0, ort_logits_0)

        # 3. Cached decoder step using identical next token (argmax of PyTorch step 0)
        next_token = int(np.argmax(pt_logits_0[0, -1, :]))
        step1_ids = np.array([[next_token]], dtype=np.int64)

        pt_step1 = pt_model(
            decoder_input_ids=torch.from_numpy(step1_ids),
            encoder_outputs=(torch.from_numpy(pt_enc_out),),
            past_key_values=pt_past,
            use_cache=True,
        )
        pt_logits_1 = pt_step1.logits.numpy()

        # Map decoder_with_past inputs: input_ids + past_key_values.*
        past_input_names = [inp.name for inp in dec_past_sess.get_inputs()]
        ort_past_feed: dict[str, Any] = {"input_ids": step1_ids}
        kv_names = [n for n in past_input_names if n != "input_ids"]
        for name, tensor_val in zip(kv_names, ort_present_kvs):
            ort_past_feed[name] = tensor_val

        ort_logits_1 = dec_past_sess.run(None, ort_past_feed)[0]
        decoder_cached_stats = compute_array_diff_stats(pt_logits_1, ort_logits_1)

    # 4 & 5. Full generated sequences and normalized transcriptions
    pt_engine = PyTorchWhisperEngine(model_dir=pt_model_dir, device="cpu", cpu_threads=4)
    pt_engine.load()
    pt_res = pt_engine.transcribe(audio_path)

    onnx_engine = ONNXWhisperEngine(model_dir=onnx_model_dir, cpu_threads=4)
    onnx_engine.load()
    onnx_res = onnx_engine.transcribe(audio_path)

    normalizer = build_english_normalizer(pt_model_dir / "normalizer.json")
    pt_norm = normalize_text(pt_res.raw_text, normalizer)
    onnx_norm = normalize_text(onnx_res.raw_text, normalizer)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "audio_path": str(audio_path),
        "audio_duration_s": sample.duration_s,
        "encoder_last_hidden_state": encoder_stats,
        "decoder_initial_logits": decoder_init_stats,
        "decoder_cached_step_logits": decoder_cached_stats,
        "transcription": {
            "pytorch_raw": pt_res.raw_text,
            "onnx_raw": onnx_res.raw_text,
            "pytorch_normalized": pt_norm,
            "onnx_normalized": onnx_norm,
            "exact_raw_match": pt_res.raw_text == onnx_res.raw_text,
            "exact_normalized_match": pt_norm == onnx_norm,
            "pytorch_token_count": pt_res.token_count,
            "onnx_token_count": onnx_res.token_count,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate PyTorch vs ONNX FP32 numerical & transcription parity.")
    parser.add_argument("--pt-model", type=Path, default=REPO_ROOT / "models/whisper-tiny-en-fp32")
    parser.add_argument("--onnx-model", type=Path, default=REPO_ROOT / "models/whisper-tiny-en-onnx-fp32")
    parser.add_argument("--audio", type=Path, default=REPO_ROOT / "data/sample.wav")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/onnx_fp32/parity_validation.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_parity_validation(args.pt_model, args.onnx_model, args.audio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Parity validation written to {args.output}")
    print(f"  Encoder diff: {report['encoder_last_hidden_state']}")
    print(f"  Decoder init logits diff: {report['decoder_initial_logits']}")
    print(f"  Decoder cached logits diff: {report['decoder_cached_step_logits']}")
    print(f"  Exact normalized match: {report['transcription']['exact_normalized_match']}")
    print(f"  ONNX transcription: {report['transcription']['onnx_raw']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
