"""Stage bundled & external Whisper ONNX models, dev-clean-15 WAV dataset, and parity fixtures for Android."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.asr_engine import load_audio_16k_mono

COMMON_ASSET_FILES = [
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "vocab.json",
    "merges.txt",
    "normalizer.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "added_tokens.json",
]

MODEL_SPECS = [
    {
        "id": "dyn_int8_embed_int8",
        "display_name": "Dynamic INT8 + INT8 Embeddings (Primary)",
        "precision": "MatMul: INT8 per-channel | Embed: INT8 per-row | Softmax/LN/Conv: FP32",
        "source_dir": "models/whisper-tiny-en-onnx-int8-perchannel-embed-int8",
        "decoder_layout": "merged",
        "bundled": True,
        "experimental": False,
        "pc_dev_wer_pct": 6.3084,
        "pc_inf_rtf": 0.0682,
    },
    {
        "id": "fp32_compact",
        "display_name": "Compact FP32 ONNX (Reference)",
        "precision": "FP32 (merged decoder)",
        "source_dir": "models/whisper-tiny-en-onnx-fp32-compact",
        "decoder_layout": "merged",
        "bundled": True,
        "experimental": False,
        "pc_dev_wer_pct": 6.1682,
        "pc_inf_rtf": 0.1510,
    },
    {
        "id": "dyn_int8_embed_fp16",
        "display_name": "Dynamic INT8 + FP16 Embeddings",
        "precision": "MatMul: INT8 per-channel | Embed: FP16 | Softmax/LN/Conv: FP32",
        "source_dir": "models/whisper-tiny-en-onnx-int8-perchannel-embed-fp16",
        "decoder_layout": "merged",
        "bundled": False,
        "experimental": False,
        "pc_dev_wer_pct": 6.2150,
        "pc_inf_rtf": 0.0734,
    },
    {
        "id": "dyn_int8_perchannel",
        "display_name": "Dynamic INT8 Per-Channel (FP32 Embed)",
        "precision": "MatMul: INT8 per-channel | Embed/Softmax/LN/Conv: FP32",
        "source_dir": "models/whisper-tiny-en-onnx-int8-perchannel",
        "decoder_layout": "merged",
        "bundled": False,
        "experimental": False,
        "pc_dev_wer_pct": 6.2150,
        "pc_inf_rtf": 0.0921,
    },
    {
        "id": "dyn_int8_pertensor",
        "display_name": "Dynamic INT8 Per-Tensor (FP32 Embed)",
        "precision": "MatMul: INT8 per-tensor | Embed/Softmax/LN/Conv: FP32",
        "source_dir": "models/whisper-tiny-en-onnx-int8-pertensor",
        "decoder_layout": "merged",
        "bundled": False,
        "experimental": False,
        "pc_dev_wer_pct": 6.4953,
        "pc_inf_rtf": 0.1039,
    },
    {
        "id": "selective_stat_noffn",
        "display_name": "Selective Static INT8 (Enc No-FFN + StatDec)",
        "precision": "Static QDQ QUInt8/QInt8 (Enc FFN/Softmax/LN in FP32)",
        "source_dir": "models/whisper-tiny-en-onnx-selective-stat-enc-no-ffn",
        "decoder_layout": "merged",
        "bundled": False,
        "experimental": False,
        "pc_dev_wer_pct": 5.6075,
        "pc_inf_rtf": 0.0828,
    },
    {
        "id": "fp16_storage",
        "display_name": "FP16-Storage ONNX (Separate Decoders)",
        "precision": "FP16 weight storage (CPU Cast/FP32 compute fallback)",
        "source_dir": "models/whisper-tiny-en-onnx-fp16",
        "decoder_layout": "separate",
        "bundled": False,
        "experimental": False,
        "pc_dev_wer_pct": 6.1682,
        "pc_inf_rtf": 0.1106,
    },
    {
        "id": "static_int8_minmax100",
        "display_name": "[EXPERIMENTAL] Static INT8 MinMax-100",
        "precision": "Static QDQ QUInt8/QInt8 (high WER on dev-clean)",
        "source_dir": "models/whisper-tiny-en-onnx-static-minmax_100",
        "decoder_layout": "merged",
        "bundled": False,
        "experimental": True,
        "pc_dev_wer_pct": 124.3925,
        "pc_inf_rtf": 0.0687,
    },
    {
        "id": "dyn_int8_embed_int4",
        "display_name": "[EXPERIMENTAL] Dynamic INT8 + INT4 Embeddings",
        "precision": "MatMul: INT8 | Embed: packed INT4 (high WER)",
        "source_dir": "models/whisper-tiny-en-onnx-int8-perchannel-embed-int4",
        "decoder_layout": "merged",
        "bundled": False,
        "experimental": True,
        "pc_dev_wer_pct": 22.0561,
        "pc_inf_rtf": 0.0706,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _required_files_for_layout(layout: str) -> list[str]:
    graphs = ["encoder_model.onnx"]
    if layout == "merged":
        graphs.append("decoder_model_merged.onnx")
    elif layout == "separate":
        graphs.extend(["decoder_model.onnx", "decoder_with_past_model.onnx"])
    else:
        raise ValueError(f"Unknown decoder_layout: {layout}")
    return graphs + COMMON_ASSET_FILES


def _copy_and_hash_dir(src_dir: Path, dst_dir: Path, req_files: list[str]) -> tuple[int, dict[str, Any]]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, Any] = {}
    total_bytes = 0
    for fname in req_files:
        src_f = src_dir / fname
        if not src_f.is_file():
            raise FileNotFoundError(f"Missing required model file: {src_f}")
        dst_f = dst_dir / fname
        shutil.copy2(src_f, dst_f)
        sz = dst_f.stat().st_size
        total_bytes += sz
        files_meta[fname] = {"size_bytes": sz, "sha256": sha256_file(dst_f)}
    return total_bytes, files_meta


def stage_dev_clean_15_wavs(assets_dir: Path) -> None:
    """Convert dev-clean-15-screen FLACs to 16 kHz mono WAVs for offline Android accuracy eval."""
    screen_csv = REPO_ROOT / "data/manifests/dev-clean-15-screen.csv"
    if not screen_csv.is_file():
        return
    ds_dir = assets_dir / "datasets/dev_clean_15"
    ds_dir.mkdir(parents=True, exist_ok=True)

    with screen_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    items: list[dict[str, Any]] = []
    for row in rows:
        sid = row["sample_id"]
        src_audio = REPO_ROOT / row["audio_path"]
        if not src_audio.is_file():
            continue
        sample = load_audio_16k_mono(src_audio)
        wav_name = f"{sid}.wav"
        sf.write(str(ds_dir / wav_name), sample.waveform, 16000, subtype="PCM_16")
        items.append(
            {
                "sample_id": sid,
                "audio_file": wav_name,
                "duration_s": round(sample.duration_s, 6),
                "split": row["split"],
                "reference_text": row["reference_text"],
            }
        )

    with (ds_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump({"dataset_id": "dev_clean_15", "sample_count": len(items), "samples": items}, f, indent=2)
    print(f"Staged {len(items)} WAVs for dev_clean_15 -> {ds_dir}")


def stage_parity_fixtures(assets_dir: Path) -> None:
    """Copy sample.wav reference tensors into assets/fixtures/sample_parity/ for on-device parity test."""
    src_dir = REPO_ROOT / "data/android_fixtures/fp32_compact"
    if not src_dir.is_dir():
        return
    dst_dir = assets_dir / "fixtures/sample_parity"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("input_features.f32", "encoder_hidden_states.f32", "decoder_step0_logits.f32", "fixture_meta.json"):
        s = src_dir / fname
        if s.is_file():
            shutil.copy2(s, dst_dir / fname)
    print(f"Staged parity fixtures -> {dst_dir}")


def stage_all(assets_dir: Path, external_staging_dir: Path) -> dict[str, Any]:
    models_root = assets_dir / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        src_dir = REPO_ROOT / spec["source_dir"]
        if not src_dir.is_dir():
            print(f"Skipping missing model dir: {src_dir}")
            continue
        req_files = _required_files_for_layout(spec["decoder_layout"])

        if spec["bundled"]:
            dst_dir = models_root / spec["id"]
            total_bytes, files_meta = _copy_and_hash_dir(src_dir, dst_dir, req_files)
            print(f"Bundled {spec['id']} -> {dst_dir} ({round(total_bytes / 1e6, 2)} MB)")
        else:
            ext_dir = external_staging_dir / spec["id"]
            total_bytes, files_meta = _copy_and_hash_dir(src_dir, ext_dir, req_files)
            print(f"Staged external {spec['id']} -> {ext_dir} ({round(total_bytes / 1e6, 2)} MB)")

        manifest_entries.append(
            {
                "id": spec["id"],
                "display_name": spec["display_name"],
                "precision": spec["precision"],
                "decoder_layout": spec["decoder_layout"],
                "bundled": spec["bundled"],
                "experimental": spec["experimental"],
                "encoder_file": "encoder_model.onnx",
                "decoder_file": "decoder_model_merged.onnx" if spec["decoder_layout"] == "merged" else "decoder_model.onnx",
                "decoder_with_past_file": None if spec["decoder_layout"] == "merged" else "decoder_with_past_model.onnx",
                "total_size_bytes": total_bytes,
                "total_size_mb": round(total_bytes / 1e6, 2),
                "pc_dev_wer_pct": spec["pc_dev_wer_pct"],
                "pc_inf_rtf": spec["pc_inf_rtf"],
                "required_runtime": "com.microsoft.onnxruntime:onnxruntime-android:1.32.0",
                "files": files_meta,
            }
        )

    audio_dst = assets_dir / "audio/sample.wav"
    audio_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data/sample.wav", audio_dst)

    mel_src = REPO_ROOT / "data/android_fixtures/dyn_int8_embed_int8/mel_filters_201x80.f32"
    if mel_src.is_file():
        dsp_dst = assets_dir / "dsp/mel_filters_201x80.f32"
        dsp_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mel_src, dsp_dst)

    stage_dev_clean_15_wavs(assets_dir)
    stage_parity_fixtures(assets_dir)

    manifest = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "models": manifest_entries}
    manifest_path = models_root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote Android manifest (9 models) -> {manifest_path}")
    return manifest


def push_external_model_adb(model_id: str, external_staging_dir: Path) -> None:
    adb = r"C:\Users\marat\AppData\Local\Android\Sdk\platform-tools\adb.exe"
    src_dir = external_staging_dir / model_id
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Staged external model not found: {src_dir}")
    remote_dir = f"/sdcard/Android/data/com.edgeasr.app/files/models/{model_id}"
    subprocess.run([adb, "shell", "mkdir", "-p", remote_dir], check=True)
    for f in src_dir.iterdir():
        if f.is_file():
            subprocess.run([adb, "push", str(f), f"{remote_dir}/{f.name}"], check=True)
    print(f"Pushed {model_id} to {remote_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage Android models, datasets, and parity fixtures.")
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "mobile/app/src/main/assets")
    parser.add_argument("--external-dir", type=Path, default=REPO_ROOT / "data/android_staged_models")
    parser.add_argument("--push-adb", type=str, default=None, help="Optional external model_id to push via ADB.")
    args = parser.parse_args()

    stage_all(args.assets_dir, args.external_dir)
    if args.push_adb:
        push_external_model_adb(args.push_adb, args.external_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
