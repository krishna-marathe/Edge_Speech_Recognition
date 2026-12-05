"""Aggregate Phase 4 static INT8 benchmarks, run mobile usability checks, and generate charts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import compute_compression_ratio, compute_speedup
from eval.phase3_report import check_mobile_usability_summary, find_latest_summary


def generate_phase4_charts(
    static_rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    charts_dir: Path,
    pt_wer_pp: float,
) -> list[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1 & 2. Calibration sample count vs WER & Quantization time (MinMax QUInt8)
    sc_rows = sorted(
        [r for r in static_rows if r["calibration_method"] == "MinMax" and not r["include_conv"]],
        key=lambda r: r["calibration_utterances"],
    )
    if sc_rows:
        xs = [r["calibration_utterances"] for r in sc_rows]
        wers = [r["wer_percent"] for r in sc_rows]
        qtimes = [r["quantization_time_s"] for r in sc_rows]

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(xs, wers, marker="o", linewidth=2, color="#2563eb")
        for x, y in zip(xs, wers):
            ax.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        ax.set_xlabel("Calibration Utterances")
        ax.set_ylabel("Corpus WER (%) on dev-clean-100")
        ax.set_title("Phase 4: Calibration Sample Count vs WER (MinMax QDQ)")
        fig.tight_layout()
        p1 = charts_dir / "calibration_samples_vs_wer.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved.append(str(p1))

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(xs, qtimes, marker="s", linewidth=2, color="#059669")
        for x, y in zip(xs, qtimes):
            ax.annotate(f"{y:.1f}s", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        ax.set_xlabel("Calibration Utterances")
        ax.set_ylabel("Quantization Wall Time (s)")
        ax.set_title("Phase 4: Calibration Sample Count vs Quantization Time")
        fig.tight_layout()
        p2 = charts_dir / "calibration_samples_vs_time.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved.append(str(p2))

    # 3. Calibration method / config vs WER
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    s_labels = [r["label"] for r in static_rows]
    s_wers = [r["wer_percent"] for r in static_rows]
    bars = ax.bar(s_labels, s_wers, color="#8b5cf6")
    ax.set_ylabel("Corpus WER (%)")
    ax.set_title("Phase 4: Static INT8 Variants WER Comparison")
    ax.tick_params(axis="x", rotation=20)
    for b, v in zip(bars, s_wers):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p3 = charts_dir / "calibration_method_vs_wer.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Dynamic vs Static INT8 Latency
    lat_rows = [r for r in all_rows if r.get("perf_inf_median_s") is not None]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    l_labels = [r["label"] for r in lat_rows]
    l_vals = [r["perf_inf_median_s"] for r in lat_rows]
    bars = ax.bar(l_labels, l_vals, color="#f59e0b")
    ax.set_ylabel("Median Inference Latency (s)")
    ax.set_title("Phase 4: Dynamic vs Static INT8 Median Inference Latency (4 Threads)")
    ax.tick_params(axis="x", rotation=20)
    for b, v in zip(bars, l_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}s", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p4 = charts_dir / "dynamic_vs_static_latency.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    # 5. WER vs Latency
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r in lat_rows:
        ax.scatter(r["perf_inf_rtf"], r["wer_percent"], s=90)
        ax.annotate(r["label"], (r["perf_inf_rtf"], r["wer_percent"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axhline(pt_wer_pp + 1.0, color="#ef4444", linestyle="--", linewidth=1.2, label="+1.0 pp Threshold")
    ax.set_xlabel("Aggregate Inference RTF")
    ax.set_ylabel("Corpus WER (%)")
    ax.set_title("Phase 4: WER vs Inference RTF")
    ax.legend()
    fig.tight_layout()
    p5 = charts_dir / "wer_vs_latency.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(str(p5))

    # 6. Model Size vs WER
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r in all_rows:
        ax.scatter(r["total_artifact_mb"], r["wer_percent"], s=90)
        ax.annotate(r["label"], (r["total_artifact_mb"], r["wer_percent"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axvline(60.0, color="#ef4444", linestyle="--", linewidth=1.2, label="60 MB Target")
    ax.axhline(pt_wer_pp + 1.0, color="#f97316", linestyle="--", linewidth=1.2, label="+1.0 pp Threshold")
    ax.set_xlabel("Complete Deployment Size (MB)")
    ax.set_ylabel("Corpus WER (%)")
    ax.set_title("Phase 4: Model Size vs WER")
    ax.legend()
    fig.tight_layout()
    p6 = charts_dir / "model_size_vs_wer.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 4 comparison tables, mobile checks, and charts.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/phase4")
    args = parser.parse_args()

    compact_fp32 = find_latest_summary(REPO_ROOT / "results/phase3/onnx_fp32_compact")
    dyn_pc = find_latest_summary(REPO_ROOT / "results/phase3/onnx_int8_perchannel")

    compact_bytes = int(compact_fp32["model_artifact_sizes"]["total_artifact_bytes"])
    compact_inf_med = float(compact_fp32["performance"]["inference_latency_stats"]["median_s"])
    pt_wer_pp = float(compact_fp32["accuracy"]["wer_percent"])

    static_specs = [
        ("Static MinMax-50", "minmax_50", False),
        ("Static MinMax-100", "minmax_100", False),
        ("Static MinMax-200", "minmax_200", False),
        ("Static MinMax-500", "minmax_500", False),
        ("Static MinMax-100+Conv", "minmax_100_conv", True),
    ]

    static_rows: list[dict[str, Any]] = []
    mobile_checks: dict[str, Any] = {}

    for label, tag, inc_conv in static_specs:
        bench_dir = args.out_dir / tag
        rep_path = args.out_dir / f"static_quant_{tag}.json"
        if not bench_dir.is_dir() or not rep_path.is_file():
            continue
        bench = find_latest_summary(bench_dir)
        qrep = json.loads(rep_path.read_text(encoding="utf-8"))

        total_b = int(bench["model_artifact_sizes"]["total_artifact_bytes"])
        wer_pp = float(bench["accuracy"]["wer_percent"])
        perf = bench.get("performance")
        inf_med = float(perf["inference_latency_stats"]["median_s"]) if perf else None

        static_rows.append(
            {
                "label": label,
                "tag": tag,
                "calibration_method": qrep["calibration_method"],
                "calibration_utterances": qrep["calibration_utterances"],
                "decoder_with_past_records": qrep["decoder_with_past_records"],
                "include_conv": inc_conv,
                "quantization_time_s": qrep["quantization_time_s"],
                "total_artifact_mb": round(total_b / 1e6, 2),
                "compression_vs_compact_fp32": round(compute_compression_ratio(compact_bytes, total_b), 3),
                "wer_percent": round(wer_pp, 4),
                "wer_delta_vs_fp32_pp": round(wer_pp - pt_wer_pp, 4),
                "substitutions": bench["accuracy"]["substitutions"],
                "deletions": bench["accuracy"]["deletions"],
                "insertions": bench["accuracy"]["insertions"],
                "perf_inf_rtf": perf["aggregate_inference_rtf"] if perf else None,
                "perf_e2e_rtf": perf["aggregate_end_to_end_rtf"] if perf else None,
                "perf_inf_median_s": round(inf_med, 4) if inf_med is not None else None,
                "perf_inf_p95_s": round(perf["inference_latency_stats"]["p95_s"], 4) if perf else None,
                "speedup_vs_compact_fp32": round(compute_speedup(compact_inf_med, inf_med), 3) if inf_med else None,
                "load_time_s": round(bench["model_load_time_s"], 4),
                "rss_sampled_peak_mb": round(bench["memory"]["rss_sampled_peak_mb"], 2),
            }
        )
        mdir = REPO_ROOT / "models" / f"whisper-tiny-en-onnx-static-{tag}"
        if mdir.is_dir():
            mobile_checks[tag] = check_mobile_usability_summary(mdir)

    baseline_rows = [
        {
            "label": "ONNX FP32 Compact",
            "tag": "fp32_compact",
            "calibration_method": "None",
            "calibration_utterances": 0,
            "decoder_with_past_records": 0,
            "include_conv": False,
            "quantization_time_s": 0.0,
            "total_artifact_mb": round(compact_bytes / 1e6, 2),
            "compression_vs_compact_fp32": 1.0,
            "wer_percent": round(pt_wer_pp, 4),
            "wer_delta_vs_fp32_pp": 0.0,
            "substitutions": compact_fp32["accuracy"]["substitutions"],
            "deletions": compact_fp32["accuracy"]["deletions"],
            "insertions": compact_fp32["accuracy"]["insertions"],
            "perf_inf_rtf": compact_fp32["performance"]["aggregate_inference_rtf"],
            "perf_e2e_rtf": compact_fp32["performance"]["aggregate_end_to_end_rtf"],
            "perf_inf_median_s": round(compact_inf_med, 4),
            "perf_inf_p95_s": round(compact_fp32["performance"]["inference_latency_stats"]["p95_s"], 4),
            "speedup_vs_compact_fp32": 1.0,
            "load_time_s": round(compact_fp32["model_load_time_s"], 4),
            "rss_sampled_peak_mb": round(compact_fp32["memory"]["rss_sampled_peak_mb"], 2),
        },
        {
            "label": "DynINT8 Per-Channel",
            "tag": "dyn_perchannel",
            "calibration_method": "Dynamic",
            "calibration_utterances": 0,
            "decoder_with_past_records": 0,
            "include_conv": False,
            "quantization_time_s": 0.0,
            "total_artifact_mb": round(dyn_pc["model_artifact_sizes"]["total_artifact_bytes"] / 1e6, 2),
            "compression_vs_compact_fp32": round(compute_compression_ratio(compact_bytes, dyn_pc["model_artifact_sizes"]["total_artifact_bytes"]), 3),
            "wer_percent": round(float(dyn_pc["accuracy"]["wer_percent"]), 4),
            "wer_delta_vs_fp32_pp": round(float(dyn_pc["accuracy"]["wer_percent"]) - pt_wer_pp, 4),
            "substitutions": dyn_pc["accuracy"]["substitutions"],
            "deletions": dyn_pc["accuracy"]["deletions"],
            "insertions": dyn_pc["accuracy"]["insertions"],
            "perf_inf_rtf": dyn_pc["performance"]["aggregate_inference_rtf"],
            "perf_e2e_rtf": dyn_pc["performance"]["aggregate_end_to_end_rtf"],
            "perf_inf_median_s": round(float(dyn_pc["performance"]["inference_latency_stats"]["median_s"]), 4),
            "perf_inf_p95_s": round(dyn_pc["performance"]["inference_latency_stats"]["p95_s"], 4),
            "speedup_vs_compact_fp32": round(compute_speedup(compact_inf_med, float(dyn_pc["performance"]["inference_latency_stats"]["median_s"])), 3),
            "load_time_s": round(dyn_pc["model_load_time_s"], 4),
            "rss_sampled_peak_mb": round(dyn_pc["memory"]["rss_sampled_peak_mb"], 2),
        },
    ]

    all_rows = baseline_rows + static_rows
    csv_path = args.out_dir / "phase4_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    charts = generate_phase4_charts(static_rows, all_rows, args.out_dir / "charts", pt_wer_pp=pt_wer_pp)
    summary_path = args.out_dir / "phase4_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "comparison_rows": all_rows,
                "mobile_usability_checks": mobile_checks,
                "generated_charts": charts,
            },
            f,
            indent=2,
        )

    print(f"Phase 4 comparison saved to {csv_path} and {summary_path}")
    print(f"Charts generated: {len(charts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
