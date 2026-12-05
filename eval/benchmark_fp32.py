"""Formal FP32 benchmark runner for Whisper Tiny English (Accuracy & Performance modes)."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import sys
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.analyze_generation_errors import detect_repetition
from eval.memory import (
    MemoryReport,
    RSSSampler,
    get_cuda_memory_snapshot,
    get_process_rss_bytes,
    reset_cuda_peak_memory,
)
from eval.metrics import (
    build_english_normalizer,
    compute_artifact_sizes,
    compute_corpus_wer,
    compute_latency_stats,
    compute_rtf,
    normalize_text,
)
from src.asr_engine import ASREngine, PyTorchWhisperEngine
from src.onnx_asr_engine import ONNXWhisperEngine


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_model_artifact_hashes(model_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for item in sorted(model_dir.rglob("*")):
        if item.is_file():
            rel = item.relative_to(model_dir).as_posix()
            hashes[rel] = sha256_file(item)
    return hashes


def load_manifest(manifest_path: Path, limit: int | None = None) -> list[dict[str, str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        if limit <= 0:
            raise ValueError(f"--limit must be positive, got {limit}")
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"Manifest {manifest_path} yielded 0 rows.")
    return rows


def set_reproducibility_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_environment_metadata(device: str) -> dict[str, Any]:
    pkgs = [
        "torch",
        "torchaudio",
        "transformers",
        "optimum",
        "optimum-onnx",
        "onnx",
        "onnxruntime",
        "datasets",
        "jiwer",
        "librosa",
        "soundfile",
        "numpy",
        "pandas",
        "psutil",
    ]
    versions: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    gpu_info: dict[str, Any] | None = None
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "total_vram_mb": round(props.total_memory / 1e6, 2),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        }

    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_processor": platform.processor(),
        "cpu_logical_cores": psutil_cpu_count(logical=True),
        "cpu_physical_cores": psutil_cpu_count(logical=False),
        "gpu": gpu_info,
        "library_versions": versions,
    }


def psutil_cpu_count(logical: bool) -> int | None:
    import psutil

    return psutil.cpu_count(logical=logical)


def resolve_audio_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def run_accuracy_mode(
    engine: ASREngine,
    rows: list[dict[str, str]],
    normalizer_path: Path | None,
    predictions_csv_path: Path,
) -> dict[str, Any]:
    normalizer = build_english_normalizer(normalizer_path)
    references: list[str] = []
    predictions: list[str] = []
    norm_references: list[str] = []
    norm_predictions: list[str] = []
    inf_latencies: list[float] = []
    e2e_latencies: list[float] = []
    durations: list[float] = []
    token_counts: list[int] = []
    max_token_hits = 0
    repetition_hits = 0

    predictions_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sample_id",
            "speaker_id",
            "chapter_id",
            "split",
            "audio_path",
            "audio_duration_s",
            "inference_latency_s",
            "end_to_end_latency_s",
            "token_count",
            "reference_raw",
            "prediction_raw",
            "reference_normalized",
            "prediction_normalized",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            audio_path = resolve_audio_path(row["audio_path"])
            result = engine.transcribe(audio_path)

            ref_raw = row["reference_text"]
            pred_raw = result.raw_text
            ref_norm = normalize_text(ref_raw, normalizer)
            pred_norm = normalize_text(pred_raw, normalizer)

            references.append(ref_raw)
            predictions.append(pred_raw)
            norm_references.append(ref_norm)
            norm_predictions.append(pred_norm)
            inf_latencies.append(result.inference_latency_s)
            e2e_latencies.append(result.end_to_end_latency_s)
            durations.append(result.audio_duration_s)
            token_counts.append(result.token_count)
            if result.token_count >= 224:
                max_token_hits += 1
            if detect_repetition(pred_norm):
                repetition_hits += 1

            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "speaker_id": row["speaker_id"],
                    "chapter_id": row["chapter_id"],
                    "split": row["split"],
                    "audio_path": row["audio_path"],
                    "audio_duration_s": f"{result.audio_duration_s:.6f}",
                    "inference_latency_s": f"{result.inference_latency_s:.6f}",
                    "end_to_end_latency_s": f"{result.end_to_end_latency_s:.6f}",
                    "token_count": result.token_count,
                    "reference_raw": ref_raw,
                    "prediction_raw": pred_raw,
                    "reference_normalized": ref_norm,
                    "prediction_normalized": pred_norm,
                }
            )

    wer_res = compute_corpus_wer(norm_references, norm_predictions, already_normalized=True)
    total_audio_s = float(sum(durations))
    total_inf_s = float(sum(inf_latencies))
    total_e2e_s = float(sum(e2e_latencies))

    total_tokens = int(sum(token_counts))
    ms_per_token = round((total_inf_s * 1000.0) / total_tokens, 3) if total_tokens > 0 else 0.0

    return {
        "utterance_count": wer_res.utterance_count,
        "total_audio_duration_s": round(total_audio_s, 6),
        "wer": wer_res.wer,
        "wer_percent": round(wer_res.wer * 100.0, 4),
        "substitutions": wer_res.substitutions,
        "deletions": wer_res.deletions,
        "insertions": wer_res.insertions,
        "hits": wer_res.hits,
        "ref_words": wer_res.ref_words,
        "hyp_words": wer_res.hyp_words,
        "total_generated_tokens": total_tokens,
        "mean_generated_tokens": round(float(np.mean(token_counts)), 2),
        "median_generated_tokens": float(np.median(token_counts)),
        "ms_per_generated_token": ms_per_token,
        "max_token_limit_hits": max_token_hits,
        "max_token_limit_pct": round((max_token_hits / len(rows)) * 100.0, 2),
        "repetition_failure_count": repetition_hits,
        "repetition_failure_pct": round((repetition_hits / len(rows)) * 100.0, 2),
        "total_inference_time_s": round(total_inf_s, 6),
        "total_end_to_end_time_s": round(total_e2e_s, 6),
        "aggregate_inference_rtf": round(compute_rtf(total_inf_s, total_audio_s), 6),
        "aggregate_end_to_end_rtf": round(compute_rtf(total_e2e_s, total_audio_s), 6),
        "inference_latency_stats": asdict(compute_latency_stats(inf_latencies)),
        "end_to_end_latency_stats": asdict(compute_latency_stats(e2e_latencies)),
    }


def run_performance_mode(
    engine: ASREngine,
    perf_rows: list[dict[str, str]],
    warmup_iterations: int,
    repetitions: int,
    perf_csv_path: Path,
) -> dict[str, Any]:
    if not perf_rows:
        raise ValueError("Performance subset cannot be empty.")

    # Warm-up on first clip (untimed)
    first_audio = resolve_audio_path(perf_rows[0]["audio_path"])
    engine.warm_up(first_audio, iterations=warmup_iterations)

    inf_latencies: list[float] = []
    e2e_latencies: list[float] = []
    durations: list[float] = []
    token_counts: list[int] = []
    max_token_hits = 0
    repetition_hits = 0

    perf_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with perf_csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sample_id",
            "repetition",
            "audio_duration_s",
            "inference_latency_s",
            "end_to_end_latency_s",
            "inference_rtf",
            "end_to_end_rtf",
            "token_count",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in perf_rows:
            audio_path = resolve_audio_path(row["audio_path"])
            for rep in range(1, repetitions + 1):
                res = engine.transcribe(audio_path)
                inf_rtf = compute_rtf(res.inference_latency_s, res.audio_duration_s)
                e2e_rtf = compute_rtf(res.end_to_end_latency_s, res.audio_duration_s)

                inf_latencies.append(res.inference_latency_s)
                e2e_latencies.append(res.end_to_end_latency_s)
                durations.append(res.audio_duration_s)

                writer.writerow(
                    {
                        "sample_id": row["sample_id"],
                        "repetition": rep,
                        "audio_duration_s": f"{res.audio_duration_s:.6f}",
                        "inference_latency_s": f"{res.inference_latency_s:.6f}",
                        "end_to_end_latency_s": f"{res.end_to_end_latency_s:.6f}",
                        "inference_rtf": f"{inf_rtf:.6f}",
                        "end_to_end_rtf": f"{e2e_rtf:.6f}",
                        "token_count": res.token_count,
                    }
                )

    total_audio_s = float(sum(durations))
    total_inf_s = float(sum(inf_latencies))
    total_e2e_s = float(sum(e2e_latencies))

    return {
        "clip_count": len(perf_rows),
        "warmup_iterations": warmup_iterations,
        "repetitions_per_clip": repetitions,
        "total_timed_runs": len(inf_latencies),
        "total_audio_duration_s": round(total_audio_s, 6),
        "total_inference_time_s": round(total_inf_s, 6),
        "total_end_to_end_time_s": round(total_e2e_s, 6),
        "aggregate_inference_rtf": round(compute_rtf(total_inf_s, total_audio_s), 6),
        "aggregate_end_to_end_rtf": round(compute_rtf(total_e2e_s, total_audio_s), 6),
        "inference_latency_stats": asdict(compute_latency_stats(inf_latencies)),
        "end_to_end_latency_stats": asdict(compute_latency_stats(e2e_latencies)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Formal FP32 Whisper benchmark runner.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/benchmark.yaml")
    parser.add_argument("--backend", choices=["pytorch", "onnx"], default="pytorch")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--perf-limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=["accuracy", "performance", "both"], default="both")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    backend = args.backend
    device = args.device or ("cpu" if backend == "onnx" else cfg["runtime"]["default_device"])
    if backend == "onnx" and device != "cpu":
        raise ValueError("ONNX backend currently supports CPUExecutionProvider only (--device cpu).")
    threads = args.threads if args.threads is not None else int(cfg["runtime"]["cpu_threads"])
    warmup = args.warmup if args.warmup is not None else int(cfg["benchmark"]["warmup_iterations"])
    reps = args.reps if args.reps is not None else int(cfg["benchmark"]["performance_repetitions"])
    seed = args.seed if args.seed is not None else int(cfg["experiment"]["seed"])
    manifest_path = args.manifest or (REPO_ROOT / cfg["dataset"]["dev_manifest_subset"])
    if not manifest_path.is_absolute():
        manifest_path = REPO_ROOT / manifest_path

    perf_limit = args.perf_limit if args.perf_limit is not None else int(cfg["benchmark"]["performance_subset_size"])
    default_out = "results/onnx_fp32" if backend == "onnx" else cfg["experiment"]["output_dir"]
    base_out_dir = args.output_dir or (REPO_ROOT / default_out)
    if not base_out_dir.is_absolute():
        base_out_dir = REPO_ROOT / base_out_dir

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_prefix = "whisper-tiny-en-onnx-fp32" if backend == "onnx" else cfg["experiment"]["id"]
    exp_id = f"{exp_prefix}_{device}_{timestamp}"
    run_dir = base_out_dir / f"{device}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    set_reproducibility_seed(seed)

    if args.model_dir is not None:
        model_dir = args.model_dir if args.model_dir.is_absolute() else (REPO_ROOT / args.model_dir)
    elif backend == "onnx":
        model_dir = REPO_ROOT / "models/whisper-tiny-en-onnx-fp32"
    else:
        model_dir = REPO_ROOT / cfg["model"]["local_path"]
    sample_interval_s = float(cfg["benchmark"]["memory_sample_interval_s"])

    summary: dict[str, Any] = {
        "experiment_id": exp_id,
        "backend": backend,
        "status": "running",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "device": device,
        "seed": seed,
        "cpu_threads": threads,
        "warmup_iterations": warmup,
        "performance_repetitions": reps,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "environment": get_environment_metadata(device),
    }

    try:
        rows = load_manifest(manifest_path, limit=args.limit)
        summary["selected_sample_count"] = len(rows)

        artifact_sizes = compute_artifact_sizes(model_dir)
        model_hashes = compute_model_artifact_hashes(model_dir)
        summary["model_artifact_sizes"] = artifact_sizes
        summary["model_artifact_sha256"] = model_hashes

        rss_before = get_process_rss_bytes()
        if backend == "onnx":
            engine: ASREngine = ONNXWhisperEngine(
                model_dir=model_dir,
                cpu_threads=threads,
                sampling_rate=int(cfg["audio"]["sampling_rate"]),
                min_duration_s=float(cfg["audio"]["min_duration_s"]),
                max_duration_s=float(cfg["audio"]["max_duration_s"]),
                max_new_tokens=int(cfg["decoding"]["max_new_tokens"]),
            )
        else:
            engine = PyTorchWhisperEngine(
                model_dir=model_dir,
                device=device,
                cpu_threads=threads,
                sampling_rate=int(cfg["audio"]["sampling_rate"]),
                min_duration_s=float(cfg["audio"]["min_duration_s"]),
                max_duration_s=float(cfg["audio"]["max_duration_s"]),
                max_new_tokens=int(cfg["decoding"]["max_new_tokens"]),
                disable_tf32=bool(cfg["runtime"]["disable_tf32"]),
                float32_matmul_precision=str(cfg["runtime"]["float32_matmul_precision"]),
            )
        load_time_s = engine.load()
        rss_after = get_process_rss_bytes()
        cuda_after_load = get_cuda_memory_snapshot(device)
        summary["engine_metadata"] = engine.get_metadata()
        summary["model_load_time_s"] = round(load_time_s, 6)

        # Reset CUDA peak stats right before benchmark workload
        reset_cuda_peak_memory(device)

        with RSSSampler(interval_s=sample_interval_s) as sampler:
            if args.mode in {"accuracy", "both"}:
                summary["accuracy"] = run_accuracy_mode(
                    engine=engine,
                    rows=rows,
                    normalizer_path=model_dir / "normalizer.json",
                    predictions_csv_path=run_dir / "predictions.csv",
                )
            if args.mode in {"performance", "both"}:
                perf_rows = rows[: min(perf_limit, len(rows))]
                summary["performance"] = run_performance_mode(
                    engine=engine,
                    perf_rows=perf_rows,
                    warmup_iterations=warmup,
                    repetitions=reps,
                    perf_csv_path=run_dir / "performance_reps.csv",
                )

        cuda_peak = get_cuda_memory_snapshot(device)
        mem_report = MemoryReport(
            rss_before_load_bytes=rss_before,
            rss_after_load_bytes=rss_after,
            rss_sampled_peak_bytes=sampler.peak_rss_bytes,
            rss_sample_interval_s=sample_interval_s,
            rss_sample_count=sampler.sample_count,
            rss_limitation_note=(
                f"Process RSS sampled every {sample_interval_s:.3f}s via psutil; "
                "not an exact hardware page-fault peak."
            ),
            cuda_allocated_after_load_bytes=cuda_after_load["cuda_allocated_bytes"],
            cuda_peak_allocated_bytes=cuda_peak["cuda_peak_allocated_bytes"],
            cuda_reserved_bytes=cuda_peak["cuda_reserved_bytes"],
            cuda_peak_reserved_bytes=cuda_peak["cuda_peak_reserved_bytes"],
        )
        summary["memory"] = mem_report.to_dict()
        summary["status"] = "success"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        raise

    # Save config snapshot & summary JSON
    snapshot = {
        "base_config": cfg,
        "cli_overrides": {
            "device": device,
            "threads": threads,
            "warmup": warmup,
            "reps": reps,
            "seed": seed,
            "limit": args.limit,
            "perf_limit": perf_limit,
            "mode": args.mode,
            "manifest": str(manifest_path),
        },
    }
    with (run_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(snapshot, f, sort_keys=False)

    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Benchmark completed: {run_dir}")
    if "accuracy" in summary:
        acc = summary["accuracy"]
        print(
            f"  [Accuracy] n={acc['utterance_count']} WER={acc['wer_percent']:.2f}% "
            f"(S={acc['substitutions']}, D={acc['deletions']}, I={acc['insertions']})"
        )
    if "performance" in summary:
        perf = summary["performance"]
        print(
            f"  [Performance] clips={perf['clip_count']} reps={perf['repetitions_per_clip']} "
            f"inf_RTF={perf['aggregate_inference_rtf']:.4f} e2e_RTF={perf['aggregate_end_to_end_rtf']:.4f} "
            f"inf_median={perf['inference_latency_stats']['median_s']:.4f}s "
            f"e2e_median={perf['end_to_end_latency_stats']['median_s']:.4f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
