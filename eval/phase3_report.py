"""Aggregate Phase 3 benchmarks, run mobile usability checks, and generate Matplotlib charts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import compute_compression_ratio, compute_speedup


def find_latest_summary(folder: Path) -> dict[str, Any]:
    candidates = sorted(folder.glob("*/summary.json"))
    if not candidates:
        raise FileNotFoundError(f"No summary.json found under {folder}")
    return json.loads(candidates[-1].read_text(encoding="utf-8"))


def check_mobile_usability_summary(model_dir: Path) -> dict[str, Any]:
    """Run ORT mobile usability checker on each .onnx graph and extract key recommendation."""
    results: dict[str, Any] = {}
    for onnx_file in sorted(model_dir.glob("*.onnx")):
        proc = subprocess.run(
            [sys.executable, "-m", "onnxruntime.tools.check_onnx_model_mobile_usability", str(onnx_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        nnapi_ok = "Model should perform well with NNAPI as is: YES" in out
        cpu_rec = "For optimal performance the model should be used with the CPU EP" in out
        results[onnx_file.name] = {
            "returncode": proc.returncode,
            "nnapi_recommended": nnapi_ok,
            "cpu_ep_recommended": cpu_rec,
        }
    return results


def generate_charts(rows: list[dict[str, Any]], charts_dir: Path, pt_wer_pp: float) -> list[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    labels = [r["label"] for r in rows]
    sizes_mb = [r["total_artifact_mb"] for r in rows]
    wers = [r["wer_percent"] for r in rows]
    inf_rtfs = [r["perf_inf_rtf"] for r in rows]
    inf_medians = [r["perf_inf_median_s"] for r in rows]
    rss_mbs = [r["rss_sampled_peak_mb"] for r in rows]
    saved_paths: list[str] = []

    # 1. Model Size Comparison
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(labels, sizes_mb, color="#3b82f6")
    ax.axhline(60.0, color="#ef4444", linestyle="--", linewidth=1.5, label="Provisional Target (60 MB)")
    ax.set_ylabel("Total Deployment Size (MB)")
    ax.set_title("Phase 3: Serialized Deployment Artifact Size")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    for b, v in zip(bars, sizes_mb):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p1 = charts_dir / "model_size_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. WER Comparison
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(labels, wers, color="#10b981")
    ax.axhline(pt_wer_pp + 1.0, color="#ef4444", linestyle="--", linewidth=1.5, label=f"Max +1.0 pp Threshold ({pt_wer_pp + 1.0:.2f}%)")
    ax.set_ylabel("Corpus WER (%) on dev-clean-100")
    ax.set_title("Phase 3: Corpus Word Error Rate (WER)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    for b, v in zip(bars, wers):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p2 = charts_dir / "wer_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Latency Comparison (Median Inference Latency)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(labels, inf_medians, color="#8b5cf6")
    ax.set_ylabel("Median Inference Latency (s)")
    ax.set_title("Phase 3: 5-Clip Repeated CPU Median Inference Latency (4 Threads)")
    ax.tick_params(axis="x", rotation=20)
    for b, v in zip(bars, inf_medians):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}s", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p3 = charts_dir / "latency_comparison.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Memory Comparison (Sampled Peak RSS)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(labels, rss_mbs, color="#f59e0b")
    ax.set_ylabel("Sampled Peak Process RSS (MB)")
    ax.set_title("Phase 3: PC CPU Sampled Peak RSS (Not Mobile PSS)")
    ax.tick_params(axis="x", rotation=20)
    for b, v in zip(bars, rss_mbs):
        ax.text(b.get_x() + b.get_width() / 2, v + 20, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p4 = charts_dir / "memory_comparison.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p4))

    # 5. WER vs Latency
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(inf_rtfs, wers, s=90, color="#2563eb")
    for x, y, lbl in zip(inf_rtfs, wers, labels):
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axhline(pt_wer_pp + 1.0, color="#ef4444", linestyle="--", linewidth=1.2, label="+1.0 pp WER Threshold")
    ax.axvline(1.0, color="#6b7280", linestyle=":", linewidth=1.2, label="RTF = 1.0")
    ax.set_xlabel("Aggregate Inference RTF (5-clip Perf)")
    ax.set_ylabel("Corpus WER (%)")
    ax.set_title("Phase 3: WER vs Inference RTF")
    ax.legend()
    fig.tight_layout()
    p5 = charts_dir / "wer_vs_latency.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p5))

    # 6. WER vs Model Size
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(sizes_mb, wers, s=90, color="#059669")
    for x, y, lbl in zip(sizes_mb, wers, labels):
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axvline(60.0, color="#ef4444", linestyle="--", linewidth=1.2, label="60 MB Target")
    ax.axhline(pt_wer_pp + 1.0, color="#f97316", linestyle="--", linewidth=1.2, label="+1.0 pp WER Threshold")
    ax.set_xlabel("Complete Deployment Size (MB)")
    ax.set_ylabel("Corpus WER (%)")
    ax.set_title("Phase 3: WER vs Deployment Size")
    ax.legend()
    fig.tight_layout()
    p6 = charts_dir / "wer_vs_model_size.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p6))

    return saved_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 3 comparison tables, mobile checks, and charts.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/phase3")
    args = parser.parse_args()

    pt_acc = json.loads((REPO_ROOT / "results/fp32/cpu_20261204T180952Z/summary.json").read_text(encoding="utf-8"))
    pt_perf = json.loads((REPO_ROOT / "results/fp32/cpu_20261204T180124Z/summary.json").read_text(encoding="utf-8"))

    onnx_unmerged_acc = json.loads((REPO_ROOT / "results/onnx_fp32/cpu_20261204T181939Z/summary.json").read_text(encoding="utf-8"))
    onnx_unmerged_perf = json.loads((REPO_ROOT / "results/onnx_fp32/cpu_20261204T181704Z/summary.json").read_text(encoding="utf-8"))

    onnx_compact = find_latest_summary(args.out_dir / "onnx_fp32_compact")
    onnx_fp16 = find_latest_summary(args.out_dir / "onnx_fp16")
    onnx_pt = find_latest_summary(args.out_dir / "onnx_int8_pertensor")
    onnx_pc = find_latest_summary(args.out_dir / "onnx_int8_perchannel")

    entries = [
        ("PyTorch FP32 CPU", pt_acc, pt_perf),
        ("ONNX FP32 Unmerged", onnx_unmerged_acc, onnx_unmerged_perf),
        ("ONNX FP32 Compact", onnx_compact, onnx_compact),
        ("ONNX FP16-Storage", onnx_fp16, onnx_fp16),
        ("ONNX DynINT8 PerTensor", onnx_pt, onnx_pt),
        ("ONNX DynINT8 PerChannel", onnx_pc, onnx_pc),
    ]

    unmerged_bytes = onnx_unmerged_acc["model_artifact_sizes"]["total_artifact_bytes"]
    compact_bytes = onnx_compact["model_artifact_sizes"]["total_artifact_bytes"]
    pt_wer_pp = float(pt_acc["accuracy"]["wer_percent"])
    compact_inf_med = float(onnx_compact["performance"]["inference_latency_stats"]["median_s"])

    rows: list[dict[str, Any]] = []
    for label, acc, perf in entries:
        total_b = int(acc["model_artifact_sizes"]["total_artifact_bytes"])
        graph_b = int(acc["model_artifact_sizes"]["weight_file_bytes"])
        wer_pp = float(acc["accuracy"]["wer_percent"])
        inf_med = float(perf["performance"]["inference_latency_stats"]["median_s"])
        rows.append(
            {
                "label": label,
                "experiment_id": acc["experiment_id"],
                "total_artifact_bytes": total_b,
                "total_artifact_mb": round(total_b / 1e6, 2),
                "graph_only_mb": round(graph_b / 1e6, 2),
                "compression_vs_unmerged_onnx": round(compute_compression_ratio(unmerged_bytes, total_b), 3),
                "compression_vs_compact_onnx": round(compute_compression_ratio(compact_bytes, total_b), 3),
                "reduction_vs_unmerged_pct": round(((unmerged_bytes - total_b) / unmerged_bytes) * 100.0, 2),
                "reduction_vs_compact_pct": round(((compact_bytes - total_b) / compact_bytes) * 100.0, 2),
                "wer_percent": round(wer_pp, 4),
                "wer_delta_vs_pt_pp": round(wer_pp - pt_wer_pp, 4),
                "substitutions": acc["accuracy"]["substitutions"],
                "deletions": acc["accuracy"]["deletions"],
                "insertions": acc["accuracy"]["insertions"],
                "perf_inf_rtf": perf["performance"]["aggregate_inference_rtf"],
                "perf_e2e_rtf": perf["performance"]["aggregate_end_to_end_rtf"],
                "perf_inf_median_s": round(inf_med, 4),
                "perf_inf_p95_s": round(perf["performance"]["inference_latency_stats"]["p95_s"], 4),
                "perf_e2e_median_s": round(perf["performance"]["end_to_end_latency_stats"]["median_s"], 4),
                "speedup_vs_compact_fp32": round(compute_speedup(compact_inf_med, inf_med), 3),
                "load_time_s": round(acc["model_load_time_s"], 4),
                "rss_sampled_peak_mb": round(perf["memory"]["rss_sampled_peak_mb"], 2),
            }
        )

    csv_path = args.out_dir / "phase3_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mobile_checks = {
        "onnx_fp32_compact": check_mobile_usability_summary(REPO_ROOT / "models/whisper-tiny-en-onnx-fp32-compact"),
        "onnx_fp16": check_mobile_usability_summary(REPO_ROOT / "models/whisper-tiny-en-onnx-fp16"),
        "onnx_int8_pertensor": check_mobile_usability_summary(REPO_ROOT / "models/whisper-tiny-en-onnx-int8-pertensor"),
        "onnx_int8_perchannel": check_mobile_usability_summary(REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel"),
    }

    charts = generate_charts(rows, args.out_dir / "charts", pt_wer_pp=pt_wer_pp)

    summary_path = args.out_dir / "phase3_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "comparison_rows": rows,
                "mobile_usability_checks": mobile_checks,
                "generated_charts": charts,
            },
            f,
            indent=2,
        )

    print(f"Phase 3 comparison saved to {csv_path} and {summary_path}")
    print(f"Charts generated: {len(charts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
