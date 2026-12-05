"""Generate binary + JSON Android reference fixtures from data/sample.wav for parity testing."""

from __future__ import annotations

import argparse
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
from src.onnx_asr_engine import ONNXWhisperEngine


def write_f32_le(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(arr, dtype="<f4").tofile(str(path))


def generate_fixtures_for_model(
    model_dir: Path,
    audio_path: Path,
    out_dir: Path,
    tag: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = load_audio_16k_mono(audio_path)
    processor = WhisperProcessor.from_pretrained(model_dir, local_files_only=True)
    inputs = processor(sample.waveform, sampling_rate=sample.sample_rate, return_tensors="np")
    input_features = inputs["input_features"].astype(np.float32, copy=False)  # [1, 80, 3000]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

    enc_sess = ort.InferenceSession(str(model_dir / "encoder_model.onnx"), opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(model_dir / "decoder_model_merged.onnx"), opts, providers=["CPUExecutionProvider"])

    enc_hidden = enc_sess.run(None, {"input_features": input_features})[0]  # [1, 1500, 384]

    # Step 0: use_cache_branch=False with empty past_decoder_sequence_length=0
    init_ids = np.array([[50257, 50362]], dtype=np.int64)
    feed0: dict[str, Any] = {
        "input_ids": init_ids,
        "encoder_hidden_states": enc_hidden,
        "use_cache_branch": np.array([False], dtype=bool),
    }
    for inp in dec_sess.get_inputs():
        if inp.name not in feed0:
            shape = [0 if (isinstance(d, str) and "past_decoder" in d) else (1 if isinstance(d, str) else d) for d in inp.shape]
            feed0[inp.name] = np.zeros(shape, dtype=np.float32)

    dec0_outs = dec_sess.run(None, feed0)
    logits0 = dec0_outs[0]  # [1, 2, 51864]

    # Full transcription via ONNXWhisperEngine for ground-truth token sequence
    engine = ONNXWhisperEngine(model_dir=model_dir, cpu_threads=4, allow_spinning=False)
    engine.load()
    res = engine.transcribe(audio_path)
    with np.errstate(all="ignore"):
        pred_ids = engine.model.generate(
            **processor(sample.waveform, sampling_rate=sample.sample_rate, return_tensors="pt", return_attention_mask=True),
            do_sample=False,
            num_beams=1,
            max_new_tokens=224,
            use_cache=True,
        )[0].tolist()

    write_f32_le(out_dir / "pcm_16k.f32", sample.waveform)
    write_f32_le(out_dir / "input_features.f32", input_features)
    write_f32_le(out_dir / "encoder_hidden_states.f32", enc_hidden)
    write_f32_le(out_dir / "decoder_step0_logits.f32", logits0)

    # Also save Mel filterbank matrix from WhisperFeatureExtractor so Android DSP matches 100%
    mel_filters = np.asarray(processor.feature_extractor.mel_filters, dtype=np.float32)  # [201, 80]
    write_f32_le(out_dir / "mel_filters_201x80.f32", mel_filters)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "model_dir": str(model_dir),
        "audio_path": str(audio_path),
        "audio_duration_s": sample.duration_s,
        "pcm_sample_count": int(len(sample.waveform)),
        "input_features_shape": list(input_features.shape),
        "input_features_min": float(np.min(input_features)),
        "input_features_max": float(np.max(input_features)),
        "encoder_hidden_shape": list(enc_hidden.shape),
        "encoder_hidden_l2": float(np.linalg.norm(enc_hidden)),
        "decoder_step0_logits_shape": list(logits0.shape),
        "decoder_step0_top1_token": int(np.argmax(logits0[0, -1, :])),
        "initial_decoder_ids": [50257, 50362],
        "expected_token_ids": pred_ids,
        "expected_transcription": res.raw_text,
        "mel_filters_shape": list(mel_filters.shape),
        "decoder_inputs": [{"name": i.name, "shape": [str(d) for d in i.shape], "type": i.type} for i in dec_sess.get_inputs()],
        "decoder_outputs": [{"name": o.name, "shape": [str(d) for d in o.shape], "type": o.type} for o in dec_sess.get_outputs()],
    }
    with (out_dir / "fixture_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Android reference fixtures from sample.wav.")
    parser.add_argument("--audio", type=Path, default=REPO_ROOT / "data/sample.wav")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "data/android_fixtures")
    args = parser.parse_args()

    targets = [
        ("fp32_compact", REPO_ROOT / "models/whisper-tiny-en-onnx-fp32-compact"),
        ("dyn_int8_embed_int8", REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel-embed-int8"),
    ]
    for tag, mdir in targets:
        if mdir.is_dir():
            meta = generate_fixtures_for_model(mdir, args.audio, args.out_root / tag, tag)
            print(
                f"[{tag}] tokens={len(meta['expected_token_ids'])} | "
                f"top1={meta['decoder_step0_top1_token']} | text='{meta['expected_transcription']}'"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
