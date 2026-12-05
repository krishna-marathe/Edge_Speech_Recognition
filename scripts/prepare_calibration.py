"""Prepare disjoint nested LibriSpeech train-clean-100 calibration manifests (50/100/200/500)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from typing import Any

import certifi
from datasets import Audio, load_dataset
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_librispeech import assert_disjoint_splits, write_manifest_csv


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_existing_sample_ids(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.is_file():
        return []
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_nested_subsets(
    ordered_rows: list[dict[str, str]],
    sizes: tuple[int, ...] = (50, 100, 200, 500),
) -> dict[int, list[dict[str, str]]]:
    """Create strictly nested deterministic subsets from a common ordered list."""
    if not ordered_rows:
        raise ValueError("ordered_rows cannot be empty.")
    subsets: dict[int, list[dict[str, str]]] = {}
    for n in sorted(sizes):
        if n <= 0 or n > len(ordered_rows):
            raise ValueError(f"Requested subset size {n} out of range [1, {len(ordered_rows)}].")
        subsets[n] = list(ordered_rows[:n])
    return subsets


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare nested LibriSpeech train-clean-100 calibration manifests.")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--max-per-speaker", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-duration", type=float, default=0.5)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--audio-dir", type=Path, default=REPO_ROOT / "data/calibration_audio/train-clean-100")
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "data/manifests")
    parser.add_argument("--metadata-out", type=Path, default=REPO_ROOT / "results/phase4/calibration_manifest_metadata.json")
    args = parser.parse_args()

    # Strict TLS verification using certifi CA bundle (avoids broken system REQUESTS_CA_BUNDLE)
    os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
    os.environ["SSL_CERT_FILE"] = certifi.where()

    dev_rows = load_existing_sample_ids(args.manifests_dir / "dev-clean.csv")
    dev_ids = {r["sample_id"] for r in dev_rows}

    args.audio_dir.mkdir(parents=True, exist_ok=True)
    ds = (
        load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
        .cast_column("audio", Audio(decode=False))
        .shuffle(seed=args.seed, buffer_size=2000)
    )

    selected: list[dict[str, str]] = []
    speaker_counts: dict[str, int] = defaultdict(int)
    seen_ids: set[str] = set()
    skipped_stats = {"duplicate_or_dev_overlap": 0, "speaker_cap": 0, "duration_or_empty": 0}

    for item in ds:
        sid = str(item["id"])
        spk = str(item["speaker_id"])
        chap = str(item["chapter_id"])
        text = str(item["text"]).strip()

        if sid in seen_ids or sid in dev_ids:
            skipped_stats["duplicate_or_dev_overlap"] += 1
            continue
        if speaker_counts[spk] >= args.max_per_speaker:
            skipped_stats["speaker_cap"] += 1
            continue
        if not text:
            skipped_stats["duration_or_empty"] += 1
            continue

        raw_bytes = item["audio"]["bytes"]
        info = sf.info(io.BytesIO(raw_bytes))
        dur = float(info.duration)
        sr = int(info.samplerate)
        if dur < args.min_duration or dur > args.max_duration or sr != 16000:
            skipped_stats["duration_or_empty"] += 1
            continue

        flac_path = args.audio_dir / f"{sid}.flac"
        if not flac_path.is_file():
            flac_path.write_bytes(raw_bytes)

        rel_path = flac_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        selected.append(
            {
                "sample_id": sid,
                "speaker_id": spk,
                "chapter_id": chap,
                "split": "train-clean-100",
                "audio_path": rel_path,
                "duration_s": f"{dur:.6f}",
                "sample_rate": str(sr),
                "reference_text": text,
            }
        )
        seen_ids.add(sid)
        speaker_counts[spk] += 1

        if len(selected) >= args.max_samples:
            break

    if len(selected) < args.max_samples:
        raise RuntimeError(f"Only collected {len(selected)}/{args.max_samples} calibration samples.")

    # Verify zero overlap with dev-clean
    if dev_rows:
        assert_disjoint_splits([("dev-clean", dev_rows), ("calibration-500", selected)])

    subsets = build_nested_subsets(selected, sizes=(50, 100, 200, 500))
    manifest_meta: dict[str, Any] = {}
    for n, rows in subsets.items():
        out_csv = args.manifests_dir / f"calibration-{n}.csv"
        write_manifest_csv(rows, out_csv)
        durs = [float(r["duration_s"]) for r in rows]
        manifest_meta[f"calibration-{n}"] = {
            "path": str(out_csv),
            "sha256": sha256_file(out_csv),
            "sample_count": len(rows),
            "unique_speakers": len({r["speaker_id"] for r in rows}),
            "total_duration_s": round(sum(durs), 3),
            "min_duration_s": round(min(durs), 3),
            "max_duration_s": round(max(durs), 3),
        }
        print(
            f"Wrote {out_csv} ({len(rows)} samples, "
            f"{manifest_meta[f'calibration-{n}']['unique_speakers']} speakers, "
            f"{manifest_meta[f'calibration-{n}']['total_duration_s']}s)"
        )

    args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
    with args.metadata_out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "source": "openslr/librispeech_asr (config=clean, split=train.100, HF streaming)",
                "seed": args.seed,
                "max_per_speaker": args.max_per_speaker,
                "skipped_stats": skipped_stats,
                "disjoint_from_dev_clean": True,
                "manifests": manifest_meta,
            },
            f,
            indent=2,
        )
    print(f"Calibration metadata written to {args.metadata_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
