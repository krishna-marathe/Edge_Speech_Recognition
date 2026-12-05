"""Deterministically stage required ONNX model packages, audio, and DSP assets into mobile/."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


REQUIRED_FILES = [
    "encoder_model.onnx",
    "decoder_model_merged.onnx",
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def stage_models(assets_dir: Path) -> dict[str, Any]:
    models_root = assets_dir / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "id": "dyn_int8_embed_int8",
            "display_name": "Dynamic INT8 + INT8 Embeddings (Primary)",
            "precision": "MatMul: INT8 per-channel | Embedding: INT8 per-row | Softmax/LN/Conv: FP32",
            "source_dir": REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel-embed-int8",
            "pc_dev_wer_pct": 6.3084,
            "pc_inf_rtf": 0.0682,
        },
        {
            "id": "fp32_compact",
            "display_name": "Compact FP32 ONNX (Reference)",
            "precision": "FP32",
            "source_dir": REPO_ROOT / "models/whisper-tiny-en-onnx-fp32-compact",
            "pc_dev_wer_pct": 6.1682,
            "pc_inf_rtf": 0.1510,
        },
    ]

    staged_entries: list[dict[str, Any]] = []
    for spec in specs:
        src_dir: Path = spec["source_dir"]
        dst_dir = models_root / spec["id"]
        dst_dir.mkdir(parents=True, exist_ok=True)

        files_meta: dict[str, Any] = {}
        total_bytes = 0
        for fname in REQUIRED_FILES:
            src_f = src_dir / fname
            if not src_f.is_file():
                raise FileNotFoundError(f"Required model asset missing: {src_f}")
            dst_f = dst_dir / fname
            shutil.copy2(src_f, dst_f)
            sz = dst_f.stat().st_size
            total_bytes += sz
            files_meta[fname] = {"size_bytes": sz, "sha256": sha256_file(dst_f)}

        staged_entries.append(
            {
                "id": spec["id"],
                "display_name": spec["display_name"],
                "precision": spec["precision"],
                "encoder_file": "encoder_model.onnx",
                "decoder_file": "decoder_model_merged.onnx",
                "total_size_bytes": total_bytes,
                "total_size_mb": round(total_bytes / 1e6, 2),
                "pc_dev_wer_pct": spec["pc_dev_wer_pct"],
                "pc_inf_rtf": spec["pc_inf_rtf"],
                "required_runtime": "com.microsoft.onnxruntime:onnxruntime-android:1.32.0",
                "files": files_meta,
            }
        )
        print(f"Staged {spec['id']} -> {dst_dir} ({round(total_bytes / 1e6, 2)} MB)")

    # Stage sample.wav and Mel filterbank binary + fixture metadata
    audio_dst = assets_dir / "audio/sample.wav"
    audio_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data/sample.wav", audio_dst)

    mel_src = REPO_ROOT / "data/android_fixtures/dyn_int8_embed_int8/mel_filters_201x80.f32"
    if mel_src.is_file():
        dsp_dst = assets_dir / "dsp/mel_filters_201x80.f32"
        dsp_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mel_src, dsp_dst)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models": staged_entries,
    }
    manifest_path = models_root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote Android model manifest to {manifest_path}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage Whisper ONNX models into Android assets.")
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "mobile/app/src/main/assets")
    args = parser.parse_args()
    stage_models(args.assets_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
