"""Generate realistic FP32 Whisper encoder, initial-decoder, and cached-decoder calibration records."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import WhisperProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.asr_engine import load_audio_16k_mono


def _select_evenly_spaced_indices(total_steps: int, max_steps: int) -> set[int]:
    """Select indices spanning early, middle, and late decoding positions."""
    if total_steps <= 0 or max_steps <= 0:
        return set()
    if total_steps <= max_steps:
        return set(range(total_steps))
    indices = np.linspace(0, total_steps - 1, num=max_steps, dtype=int)
    return {int(i) for i in indices}


def generate_calibration_cache(
    manifest_path: Path,
    source_onnx_dir: Path,
    cache_dir: Path,
    max_samples: int | None = None,
    max_cached_steps_per_utterance: int = 4,
    max_new_tokens: int = 224,
    cpu_threads: int = 4,
) -> dict[str, Any]:
    """Run FP32 ONNX inference on calibration utterances and save disk-backed .npz records."""
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if max_samples is not None:
        rows = rows[:max_samples]
    if not rows:
        raise ValueError(f"No rows in calibration manifest {manifest_path}")

    enc_dir = cache_dir / "encoder"
    dec_dir = cache_dir / "decoder"
    past_dir = cache_dir / "decoder_with_past"
    for d in (enc_dir, dec_dir, past_dir):
        d.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(source_onnx_dir, local_files_only=True)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = cpu_threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

    enc_sess = ort.InferenceSession(str(source_onnx_dir / "encoder_model.onnx"), opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(source_onnx_dir / "decoder_model.onnx"), opts, providers=["CPUExecutionProvider"])
    past_sess = ort.InferenceSession(str(source_onnx_dir / "decoder_with_past_model.onnx"), opts, providers=["CPUExecutionProvider"])

    past_input_names = [inp.name for inp in past_sess.get_inputs()]
    past_kv_names = [n for n in past_input_names if n != "input_ids"]
    dec_output_names = [out.name for out in dec_sess.get_outputs()]
    past_output_names = [out.name for out in past_sess.get_outputs()]

    # Whisper tiny.en generation_config: bos=50257, forced_decoder_ids=[[1, 50362]], eos=50256
    init_ids = np.array([[50257, 50362]], dtype=np.int64)
    eos_token_id = 50256

    records_index: list[dict[str, Any]] = []
    decoder_positions: list[int] = []
    cache_lengths: list[int] = []
    total_storage_bytes = 0

    for row in rows:
        sid = row["sample_id"]
        audio_path = Path(row["audio_path"])
        if not audio_path.is_absolute():
            audio_path = REPO_ROOT / audio_path

        enc_npz = enc_dir / f"{sid}.npz"
        dec_npz = dec_dir / f"{sid}.npz"

        sample = load_audio_16k_mono(audio_path)
        inputs = processor(sample.waveform, sampling_rate=sample.sample_rate, return_tensors="np")
        input_features = inputs["input_features"].astype(np.float32, copy=False)

        # 1. Encoder forward
        enc_hidden = enc_sess.run(None, {"input_features": input_features})[0]
        if not enc_npz.is_file():
            np.savez(enc_npz, input_features=input_features)
        total_storage_bytes += enc_npz.stat().st_size

        # 2. Initial decoder forward
        dec_outs = dec_sess.run(
            None,
            {
                "input_ids": init_ids,
                "encoder_hidden_states": enc_hidden,
            },
        )
        if not dec_npz.is_file():
            np.savez(dec_npz, input_ids=init_ids, encoder_hidden_states=enc_hidden)
        total_storage_bytes += dec_npz.stat().st_size

        logits = dec_outs[0]
        # Build KV dict from dec_outs[1:] -> present.* maps to past_key_values.*
        kv_state: dict[str, np.ndarray] = {}
        for out_name, val in zip(dec_output_names[1:], dec_outs[1:]):
            past_name = out_name.replace("present.", "past_key_values.", 1)
            kv_state[past_name] = val

        # 3. Autoregressive cached decoding to collect realistic step trajectories
        next_tok = int(np.argmax(logits[0, -1, :]))
        step_snapshots: list[tuple[int, int, dict[str, np.ndarray]]] = []
        step_idx = 0
        while next_tok != eos_token_id and step_idx < max_new_tokens:
            step_ids = np.array([[next_tok]], dtype=np.int64)
            feed = {"input_ids": step_ids}
            for kname in past_kv_names:
                feed[kname] = kv_state[kname]

            # Cache length is the sequence dim of past_key_values.0.decoder.key
            past_seq_len = int(kv_state["past_key_values.0.decoder.key"].shape[2])
            step_snapshots.append((step_idx, past_seq_len, {k: v.copy() for k, v in feed.items()}))

            p_outs = past_sess.run(None, feed)
            logits = p_outs[0]
            for out_name, val in zip(past_output_names[1:], p_outs[1:]):
                past_name = out_name.replace("present.", "past_key_values.", 1)
                kv_state[past_name] = val

            next_tok = int(np.argmax(logits[0, -1, :]))
            step_idx += 1

        chosen_steps = _select_evenly_spaced_indices(len(step_snapshots), max_cached_steps_per_utterance)
        past_npz_paths: list[str] = []
        for s_idx, p_len, feed_dict in step_snapshots:
            if s_idx in chosen_steps:
                p_npz = past_dir / f"{sid}_step{s_idx:03d}.npz"
                if not p_npz.is_file():
                    np.savez(p_npz, **feed_dict)
                total_storage_bytes += p_npz.stat().st_size
                past_npz_paths.append(p_npz.relative_to(REPO_ROOT).as_posix())
                decoder_positions.append(s_idx)
                cache_lengths.append(p_len)

        records_index.append(
            {
                "sample_id": sid,
                "encoder_record": enc_npz.relative_to(REPO_ROOT).as_posix(),
                "decoder_record": dec_npz.relative_to(REPO_ROOT).as_posix(),
                "decoder_with_past_records": past_npz_paths,
                "total_decode_steps": len(step_snapshots),
            }
        )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "utterance_count": len(records_index),
        "encoder_record_count": len(records_index),
        "decoder_record_count": len(records_index),
        "decoder_with_past_record_count": len(decoder_positions),
        "max_cached_steps_per_utterance": max_cached_steps_per_utterance,
        "decoder_position_stats": {
            "min": int(min(decoder_positions)) if decoder_positions else 0,
            "median": float(np.median(decoder_positions)) if decoder_positions else 0.0,
            "max": int(max(decoder_positions)) if decoder_positions else 0,
        },
        "cache_length_stats": {
            "min": int(min(cache_lengths)) if cache_lengths else 0,
            "median": float(np.median(cache_lengths)) if cache_lengths else 0.0,
            "max": int(max(cache_lengths)) if cache_lengths else 0,
        },
        "cache_storage_bytes": int(total_storage_bytes),
        "cache_storage_mb": round(total_storage_bytes / 1e6, 2),
        "records": records_index,
    }

    index_path = cache_dir / "cache_index.json"
    with index_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate FP32 Whisper calibration cache.")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/manifests/calibration-500.csv")
    parser.add_argument("--source-onnx", type=Path, default=REPO_ROOT / "models/whisper-tiny-en-onnx-fp32")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data/calibration_cache")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-cached-steps", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    summary = generate_calibration_cache(
        manifest_path=args.manifest,
        source_onnx_dir=args.source_onnx,
        cache_dir=args.cache_dir,
        max_samples=args.max_samples,
        max_cached_steps_per_utterance=args.max_cached_steps,
        cpu_threads=args.threads,
    )
    print(
        f"Calibration cache ready: {summary['utterance_count']} utterances | "
        f"enc={summary['encoder_record_count']} | dec={summary['decoder_record_count']} | "
        f"past={summary['decoder_with_past_record_count']} | size={summary['cache_storage_mb']} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
