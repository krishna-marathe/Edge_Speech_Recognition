"""Download, verify, extract, and build reproducible manifests for LibriSpeech."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import random
import tarfile
from typing import Iterable

import certifi
import requests
import soundfile as sf
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]

OPENSLR_BASE_URL = "https://www.openslr.org/resources/12"
SUPPORTED_SPLITS = {
    "dev-clean": f"{OPENSLR_BASE_URL}/dev-clean.tar.gz",
    "dev-other": f"{OPENSLR_BASE_URL}/dev-other.tar.gz",
    "test-clean": f"{OPENSLR_BASE_URL}/test-clean.tar.gz",
    "test-other": f"{OPENSLR_BASE_URL}/test-other.tar.gz",
    "train-clean-100": f"{OPENSLR_BASE_URL}/train-clean-100.tar.gz",
}
MD5SUM_URL = f"{OPENSLR_BASE_URL}/md5sum.txt"


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fetch_official_md5s(timeout_s: float = 30.0) -> dict[str, str]:
    """Fetch official OpenSLR md5sum.txt over HTTPS with strict certifi TLS verification."""
    resp = requests.get(MD5SUM_URL, timeout=timeout_s, verify=certifi.where())
    resp.raise_for_status()
    mapping: dict[str, str] = {}
    for line in resp.text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            digest, filename = parts
            mapping[filename] = digest.lower()
    return mapping


def download_file_https(url: str, dest: Path, expected_md5: str | None = None, timeout_s: float = 60.0) -> Path:
    """Download file over HTTPS (TLS verified), reusing existing valid archive if present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if expected_md5 is None:
            print(f"Reusing existing archive (no MD5 provided): {dest}")
            return dest
        actual = md5_file(dest)
        if actual == expected_md5:
            print(f"Reusing verified archive: {dest} (md5={actual})")
            return dest
        print(f"Existing archive MD5 mismatch ({actual} != {expected_md5}); re-downloading.")

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    if tmp_dest.exists():
        tmp_dest.unlink()
    print(f"Downloading {url} -> {dest}", flush=True)
    with requests.get(url, stream=True, timeout=timeout_s, verify=certifi.where()) as resp:
        resp.raise_for_status()
        total_bytes = int(resp.headers.get("Content-Length", 0))
        with tmp_dest.open("wb") as f, tqdm(
            total=total_bytes or None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest.name,
            mininterval=2.0,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    tmp_dest.replace(dest)
    if expected_md5 is not None:
        actual = md5_file(dest)
        if actual != expected_md5:
            raise ValueError(f"Checksum mismatch for {dest}: expected {expected_md5}, got {actual}")
        print(f"Verified MD5 checksum for {dest.name}: {actual}")
    return dest


def safe_extract_tar_gz(archive_path: Path, extract_root: Path) -> None:
    """Safely extract a .tar.gz archive, blocking path-traversal members."""
    extract_root.mkdir(parents=True, exist_ok=True)
    resolved_root = extract_root.resolve()

    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            target_path = (resolved_root / member.name).resolve()
            if not str(target_path).startswith(str(resolved_root)):
                raise RuntimeError(f"Blocked unsafe tar member path: {member.name}")
        tar.extractall(path=resolved_root, members=members)


def build_split_manifest(
    split_dir: Path,
    split_name: str,
    repo_root: Path = REPO_ROOT,
    max_duration_s: float = 30.0,
    min_duration_s: float = 0.01,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Parse LibriSpeech .trans.txt and .flac files into manifest rows and exclusion stats."""
    if not split_dir.is_dir():
        raise FileNotFoundError(f"LibriSpeech split directory not found: {split_dir}")

    rows: list[dict[str, str]] = []
    stats = {
        "total_transcript_entries": 0,
        "valid_samples": 0,
        "missing_audio": 0,
        "empty_transcript": 0,
        "invalid_audio_or_duration": 0,
    }

    trans_files = sorted(split_dir.rglob("*.trans.txt"))
    for trans_file in trans_files:
        chapter_dir = trans_file.parent
        chapter_id = chapter_dir.name
        speaker_id = chapter_dir.parent.name

        with trans_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                stats["total_transcript_entries"] += 1
                parts = line.split(" ", 1)
                if len(parts) != 2 or not parts[1].strip():
                    stats["empty_transcript"] += 1
                    continue

                sample_id, ref_text = parts[0].strip(), parts[1].strip()
                flac_path = chapter_dir / f"{sample_id}.flac"
                if not flac_path.is_file():
                    stats["missing_audio"] += 1
                    continue

                try:
                    info = sf.info(str(flac_path))
                    duration_s = float(info.duration)
                    sample_rate = int(info.samplerate)
                except Exception:
                    stats["invalid_audio_or_duration"] += 1
                    continue

                if duration_s < min_duration_s or duration_s > max_duration_s:
                    stats["invalid_audio_or_duration"] += 1
                    continue

                try:
                    rel_audio = flac_path.resolve().relative_to(repo_root.resolve()).as_posix()
                except ValueError:
                    rel_audio = flac_path.as_posix()

                rows.append(
                    {
                        "sample_id": sample_id,
                        "speaker_id": speaker_id,
                        "chapter_id": chapter_id,
                        "split": split_name,
                        "audio_path": rel_audio,
                        "duration_s": f"{duration_s:.6f}",
                        "sample_rate": str(sample_rate),
                        "reference_text": ref_text,
                    }
                )
                stats["valid_samples"] += 1

    rows.sort(key=lambda r: r["sample_id"])
    return rows, stats


def select_stratified_subset(
    rows: list[dict[str, str]],
    subset_size: int,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Deterministically select samples across multiple speakers using round-robin stratified sampling."""
    if subset_size <= 0:
        raise ValueError("subset_size must be positive.")
    if subset_size >= len(rows):
        return list(rows)

    rng = random.Random(seed)
    by_speaker: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker_id"]].append(row)

    speaker_ids = sorted(by_speaker.keys())
    rng.shuffle(speaker_ids)
    for spk in speaker_ids:
        rng.shuffle(by_speaker[spk])

    selected: list[dict[str, str]] = []
    idx = 0
    while len(selected) < subset_size:
        added_in_round = False
        for spk in speaker_ids:
            if idx < len(by_speaker[spk]):
                selected.append(by_speaker[spk][idx])
                added_in_round = True
                if len(selected) == subset_size:
                    break
        if not added_in_round:
            break
        idx += 1

    return selected


def assert_disjoint_splits(manifests: Iterable[tuple[str, list[dict[str, str]]]]) -> None:
    """Verify zero sample_id overlap across calibration, development, and evaluation manifests."""
    seen: dict[str, str] = {}
    for name, rows in manifests:
        for row in rows:
            sid = row["sample_id"]
            if sid in seen:
                raise ValueError(f"Sample ID '{sid}' appears in both '{seen[sid]}' and '{name}'.")
            seen[sid] = name


def write_manifest_csv(rows: list[dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "speaker_id",
        "chapter_id",
        "split",
        "audio_path",
        "duration_s",
        "sample_rate",
        "reference_text",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare LibriSpeech splits and deterministic manifests.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev-clean"],
        choices=sorted(SUPPORTED_SPLITS.keys()),
        help="LibriSpeech splits to download and prepare (default: dev-clean only).",
    )
    parser.add_argument("--downloads-dir", type=Path, default=REPO_ROOT / "data/downloads")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data/raw")
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "data/manifests")
    parser.add_argument("--subset-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--skip-download", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    md5s: dict[str, str] = {}
    if not args.skip_download:
        md5s = fetch_official_md5s()

    for split in args.splits:
        url = SUPPORTED_SPLITS[split]
        archive_name = f"{split}.tar.gz"
        archive_path = args.downloads_dir / archive_name
        split_extracted_dir = args.raw_dir / "LibriSpeech" / split

        if not args.skip_download:
            expected_md5 = md5s.get(archive_name)
            download_file_https(url, archive_path, expected_md5=expected_md5)
            if not split_extracted_dir.is_dir():
                print(f"Extracting {archive_path} -> {args.raw_dir}")
                safe_extract_tar_gz(archive_path, args.raw_dir)
            else:
                print(f"Using existing extracted directory: {split_extracted_dir}")

        rows, stats = build_split_manifest(
            split_dir=split_extracted_dir,
            split_name=split,
            repo_root=REPO_ROOT,
            max_duration_s=args.max_duration,
        )
        full_manifest_path = args.manifests_dir / f"{split}.csv"
        write_manifest_csv(rows, full_manifest_path)

        print(f"\nSplit '{split}' manifest written to {full_manifest_path}")
        print(f"  Stats: {stats}")

        if split == "dev-clean" and args.subset_size > 0:
            subset = select_stratified_subset(rows, subset_size=args.subset_size, seed=args.seed)
            subset_path = args.manifests_dir / f"dev-clean-{args.subset_size}.csv"
            write_manifest_csv(subset, subset_path)
            unique_speakers = len({r["speaker_id"] for r in subset})
            total_dur = sum(float(r["duration_s"]) for r in subset)
            print(
                f"  Subset ({len(subset)} samples, {unique_speakers} speakers, "
                f"{total_dur:.2f}s audio, seed={args.seed}) written to {subset_path}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
