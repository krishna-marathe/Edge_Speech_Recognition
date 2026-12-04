"""Evaluation metrics, text normalization, artifact sizing, and comparison utilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Sequence

import jiwer
import numpy as np
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer


@dataclass(frozen=True)
class CorpusWERResult:
    """Corpus-level WER and edit-operation counts."""

    wer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_words: int
    hyp_words: int
    utterance_count: int


@dataclass(frozen=True)
class LatencyStats:
    """Summary statistics for latency measurements in seconds."""

    count: int
    mean_s: float
    median_s: float
    std_s: float
    p95_s: float
    min_s: float
    max_s: float


def build_english_normalizer(normalizer_json_path: str | Path | None = None) -> EnglishTextNormalizer:
    """Create a deterministic Whisper EnglishTextNormalizer."""
    english_dict: dict[str, str] = {}
    if normalizer_json_path is not None:
        path = Path(normalizer_json_path)
        if path.is_file():
            with path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                english_dict = loaded
    return EnglishTextNormalizer(english_dict)


def normalize_text(text: str, normalizer: EnglishTextNormalizer | None = None) -> str:
    """Normalize text consistently for ASR WER evaluation."""
    if text is None:
        raise ValueError("Input text cannot be None.")
    norm = normalizer if normalizer is not None else build_english_normalizer()
    normalized = norm(str(text))
    return " ".join(normalized.strip().split())


def compute_corpus_wer(
    references: Sequence[str],
    predictions: Sequence[str],
    normalizer: EnglishTextNormalizer | None = None,
    already_normalized: bool = False,
) -> CorpusWERResult:
    """Compute corpus-level WER from aggregate substitution, deletion, and insertion counts."""
    if len(references) != len(predictions):
        raise ValueError(
            f"Reference count ({len(references)}) does not match prediction count ({len(predictions)})."
        )
    if len(references) == 0:
        raise ValueError("Cannot compute WER on an empty dataset.")

    norm = None if already_normalized else (normalizer or build_english_normalizer())

    norm_refs: list[str] = []
    norm_hyps: list[str] = []
    for idx, (ref, hyp) in enumerate(zip(references, predictions)):
        r = " ".join(str(ref).strip().split()) if already_normalized else normalize_text(ref, norm)
        h = " ".join(str(hyp).strip().split()) if already_normalized else normalize_text(hyp, norm)
        if not r:
            raise ValueError(f"Normalized reference at index {idx} is empty; cannot compute corpus WER.")
        norm_refs.append(r)
        norm_hyps.append(h)

    output = jiwer.process_words(norm_refs, norm_hyps)
    ref_words = int(output.hits + output.substitutions + output.deletions)
    if ref_words <= 0:
        raise ValueError("Total reference word count must be positive.")

    hyp_words = int(output.hits + output.substitutions + output.insertions)
    wer_value = float(output.substitutions + output.deletions + output.insertions) / float(ref_words)

    return CorpusWERResult(
        wer=wer_value,
        substitutions=int(output.substitutions),
        deletions=int(output.deletions),
        insertions=int(output.insertions),
        hits=int(output.hits),
        ref_words=ref_words,
        hyp_words=hyp_words,
        utterance_count=len(norm_refs),
    )


def compute_rtf(processing_time_s: float, audio_duration_s: float) -> float:
    """Compute Real-Time Factor (processing_time / audio_duration)."""
    if not np.isfinite(processing_time_s) or processing_time_s < 0:
        raise ValueError(f"Invalid processing_time_s: {processing_time_s}")
    if not np.isfinite(audio_duration_s) or audio_duration_s <= 0:
        raise ValueError(f"Invalid audio_duration_s: {audio_duration_s}")
    return float(processing_time_s) / float(audio_duration_s)


def compute_latency_stats(latencies_s: Iterable[float]) -> LatencyStats:
    """Compute mean, median, sample/population std, p95, min, and max for latencies."""
    arr = np.asarray(list(latencies_s), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute latency statistics on an empty sequence.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("Latencies must be finite and non-negative.")

    ddof = 1 if arr.size > 1 else 0
    return LatencyStats(
        count=int(arr.size),
        mean_s=float(np.mean(arr)),
        median_s=float(np.median(arr)),
        std_s=float(np.std(arr, ddof=ddof)),
        p95_s=float(np.percentile(arr, 95)),
        min_s=float(np.min(arr)),
        max_s=float(np.max(arr)),
    )


def compute_artifact_sizes(model_dir: str | Path, weight_extensions: tuple[str, ...] = (".safetensors", ".bin", ".onnx", ".onnx.data", ".tflite", ".pte")) -> dict[str, float | int]:
    """Measure actual on-disk serialized weight file size and complete artifact directory size."""
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Model directory not found: {root}")

    total_bytes = 0
    weight_bytes = 0
    file_count = 0

    for item in root.rglob("*"):
        if item.is_file():
            size = item.stat().st_size
            total_bytes += size
            file_count += 1
            name_lower = item.name.lower()
            if any(name_lower.endswith(ext) for ext in weight_extensions):
                weight_bytes += size

    return {
        "file_count": file_count,
        "weight_file_bytes": int(weight_bytes),
        "weight_file_mb": round(weight_bytes / 1e6, 4),
        "total_artifact_bytes": int(total_bytes),
        "total_artifact_mb": round(total_bytes / 1e6, 4),
    }


def compute_compression_ratio(baseline_bytes: int | float, quantized_bytes: int | float) -> float:
    """Compute compression ratio (baseline_size / quantized_size)."""
    if baseline_bytes <= 0 or quantized_bytes <= 0:
        raise ValueError("Both baseline_bytes and quantized_bytes must be positive.")
    return float(baseline_bytes) / float(quantized_bytes)


def compute_speedup(baseline_latency_s: float, candidate_latency_s: float) -> float:
    """Compute latency speedup (baseline_latency / candidate_latency)."""
    if baseline_latency_s <= 0 or candidate_latency_s <= 0:
        raise ValueError("Both baseline_latency_s and candidate_latency_s must be positive.")
    return float(baseline_latency_s) / float(candidate_latency_s)
