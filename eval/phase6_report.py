"""Aggregate Phase 6 benchmarks, run mobile usability checks, and generate Pareto charts."""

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


def generate_phase6_charts(
    rows: list[dict[str, Any]],
    hybrid_csv: Path,
    layer_csv: Path,
    charts_dir: Path,
    pt_wer_pp: float,
) -> list[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Encoder vs Decoder sensitivity (15-sample screening)
    if hybrid_csv.is_file():
        with hybrid_csv.open("r", encoding="utf-8", newline="") as f:
            hrows = list(csv.DictReader(f))
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        hl = [r["label"] for r in hrows]
        hw = [float(r["wer_percent"]) for r in hrows]
        bars = ax.bar(hl, hw, color="#6366f1")
        ax.set_ylabel("Screening WER (%) [n=15]")
        ax.set_title("Phase 6B: Encoder vs Decoder Hybrid Sensitivity")
        ax.tick_params(axis="x", rotation=25)
        for b, v in zip(bars, hw):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        p = charts_dir / "encoder_vs_decoder_sensitivity.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # 2. Layer-group sensitivity ranking
    if layer_csv.is_file():
        with layer_csv.open("r", encoding="utf-8", newline="") as f:
            lrows = list(csv.DictReader(f))
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        ll = [r["experiment"].split(" ")[0] for r in lrows]
        lw = [float(r["wer_percent"]) for r in lrows]
        bars = ax.barh(ll[::-1], lw[::-1], color="#14b8a6")
        ax.set_xlabel("Screening WER (%) [n=15] — Lower is Better")
        ax.set_title("Phase 6C: Encoder Exclusion Sensitivity Ranking")
        for b, v in zip(bars, lw[::-1]):
            ax.text(v + 2, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8)
        fig.tight_layout()
        p = charts_dir / "layer_sensitivity_ranking.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # 3 & 4. Embedding precision vs WER & Size
    emb_rows = [r for r in rows if r["tag"] in ("dyn_perchannel", "embed_fp16", "embed_int8", "embed_int4")]
    if emb_rows:
        el = [r["label"] for r in emb_rows]
        ew = [r["wer_percent"] for r in emb_rows]
        es = [r["total_artifact_mb"] for r in emb_rows]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(el, ew, color="#10b981")
        ax.axhline(pt_wer_pp + 1.0, color="#ef4444", linestyle="--", label="+1.0 pp Threshold")
        ax.set_ylabel("Corpus WER (%) on dev-clean-100")
        ax.set_title("Phase 6E: Embedding Precision vs WER")
        ax.tick_params(axis="x", rotation=15)
        ax.legend()
        for b, v in zip(bars, ew):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        p = charts_dir / "embedding_precision_vs_wer.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(el, es, color="#3b82f6")
        ax.axhline(60.0, color="#ef4444", linestyle="--", label="60 MB Target")
        ax.set_ylabel("Complete Deployment Size (MB)")
        ax.set_title("Phase 6E: Embedding Precision vs Deployment Size")
        ax.tick_params(axis="x", rotation=15)
        ax.legend()
        for b, v in zip(bars, es):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.2f} MB", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        p = charts_dir / "embedding_precision_vs_size.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # 5, 6, 7. Final Pareto: WER vs Latency, WER vs Size, Final Candidate Bar
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in rows:
        ax.scatter(r["perf_inf_rtf"], r["wer_percent"], s=95)
        ax.annotate(r["label"], (r["perf_inf_rtf"], r["wer_percent"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axhline(pt_wer_pp + 1.0, color="#ef4444", linestyle="--", label="+1.0 pp Threshold")
    ax.set_xlabel("5-Clip Inference RTF")
    ax.set_ylabel("Corpus WER (%)")
    ax.set_title("Phase 6: WER vs Inference RTF (All Final Candidates)")
    ax.legend()
    fig.tight_layout()
    p = charts_dir / "wer_vs_latency.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    fig, ax = plt.subplots(figsize=(8, 5))
    for r in rows:
        ax.scatter(r["total_artifact_mb"], r["wer_percent"], s=95)
        ax.annotate(r["label"], (r["total_artifact_mb"], r["wer_percent"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axvline(60.0, color="#ef4444", linestyle="--", label="60 MB Target")
    ax.axhline(pt_wer_pp + 1.0, color="#f97316", linestyle="--", label="+1.0 pp Threshold")
    ax.set_xlabel("Complete Deployment Size (MB)")
    ax.set_ylabel("Corpus WER (%)")
    ax.set_title("Phase 6: WER vs Complete Deployment Size (Pareto)")
    ax.legend()
    fig.tight_layout()
    p = charts_dir / "wer_vs_model_size.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    fig, ax = plt.subplots(figsize=(10, 5))
    fl = [r["label"] for r in rows]
    fs = [r["total_artifact_mb"] for r in rows]
    bars = ax.bar(fl, fs, color="#2563eb")
    ax.axhline(60.0, color="#ef4444", linestyle="--", label="60 MB Target")
    ax.set_ylabel("Complete Size (MB)")
    ax.set_title("Phase 6: Final Candidate Deployment Sizes")
    ax.tick_params(axis="x", rotation=22)
    ax.legend()
    for b, v in zip(bars, fs):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p = charts_dir / "final_candidate_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 6 comparison, Pareto, mobile checks, and charts.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/phase6")
    args = parser.parse_args()

    compact_fp32 = find_latest_summary(REPO_ROOT / "results/phase3/onnx_fp32_compact")
    fp16_ref = find_latest_summary(REPO_ROOT / "results/phase3/onnx_fp16")
    dyn_pc = find_latest_summary(REPO_ROOT / "results/phase3/onnx_int8_perchannel")

    compact_bytes = int(compact_fp32["model_artifact_sizes"]["total_artifact_bytes"])
    compact_inf_med = float(compact_fp32["performance"]["inference_latency_stats"]["median_s"])
    pt_wer_pp = float(compact_fp32["accuracy"]["wer_percent"])

    sources = [
        ("ONNX FP32 Compact", "fp32_compact", compact_fp32, REPO_ROOT / "models/whisper-tiny-en-onnx-fp32-compact"),
        ("ONNX FP16-Storage", "fp16_storage", fp16_ref, REPO_ROOT / "models/whisper-tiny-en-onnx-fp16"),
        ("DynINT8 PerChannel", "dyn_perchannel", dyn_pc, REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel"),
        ("DynINT8 + EmbedFP16", "embed_fp16", find_latest_summary(args.out_dir / "embed_fp16"), REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel-embed-fp16"),
        ("DynINT8 + EmbedINT8", "embed_int8", find_latest_summary(args.out_dir / "embed_int8"), REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel-embed-int8"),
        ("DynINT8 + EmbedINT4", "embed_int4", find_latest_summary(args.out_dir / "embed_int4"), REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel-embed-int4"),
        ("Selective DynEnc+StatDec", "sel_dynenc_statdec", find_latest_summary(args.out_dir / "sel_dynenc_statdec"), REPO_ROOT / "models/whisper-tiny-en-onnx-selective-dynenc-statdec"),
        ("Selective DynEnc+StatDec+INT4", "sel_dynenc_statdec_int4", find_latest_summary(args.out_dir / "sel_dynenc_statdec_int4"), REPO_ROOT / "models/whisper-tiny-en-onnx-selective-dynenc-statdec-embed-int4"),
        ("Selective StatEnc(NoFFN)+StatDec", "sel_stat_noffn", find_latest_summary(args.out_dir / "sel_stat_noffn"), REPO_ROOT / "models/whisper-tiny-en-onnx-selective-stat-enc-no-ffn"),
    ]

    rows: list[dict[str, Any]] = []
    mobile_checks: dict[str, Any] = {}

    for label, tag, s, mdir in sources:
        total_b = int(s["model_artifact_sizes"]["total_artifact_bytes"])
        wer_pp = float(s["accuracy"]["wer_percent"])
        perf = s["performance"]
        inf_med = float(perf["inference_latency_stats"]["median_s"])
        acc = s["accuracy"]

        rows.append(
            {
                "label": label,
                "tag": tag,
                "total_artifact_mb": round(total_b / 1e6, 2),
                "meets_60mb_target": (total_b / 1e6) <= 60.0,
                "compression_vs_compact_fp32": round(compute_compression_ratio(compact_bytes, total_b), 3),
                "wer_percent": round(wer_pp, 4),
                "wer_delta_vs_fp32_pp": round(wer_pp - pt_wer_pp, 4),
                "meets_1pp_wer_target": (wer_pp - pt_wer_pp) <= 1.0,
                "substitutions": acc["substitutions"],
                "deletions": acc["deletions"],
                "insertions": acc["insertions"],
                "mean_tokens": acc.get("mean_generated_tokens"),
                "ms_per_token": acc.get("ms_per_generated_token"),
                "max_token_hits": acc.get("max_token_limit_hits"),
                "repetition_hits": acc.get("repetition_failure_count"),
                "perf_inf_rtf": perf["aggregate_inference_rtf"],
                "perf_e2e_rtf": perf["aggregate_end_to_end_rtf"],
                "perf_inf_median_s": round(inf_med, 4),
                "perf_inf_p95_s": round(perf["inference_latency_stats"]["p95_s"], 4),
                "speedup_vs_compact_fp32": round(compute_speedup(compact_inf_med, inf_med), 3),
                "load_time_s": round(s["model_load_time_s"], 4),
                "rss_sampled_peak_mb": round(s["memory"]["rss_sampled_peak_mb"], 2),
            }
        )
        if mdir.is_dir():
            mobile_checks[tag] = check_mobile_usability_summary(mdir)

    csv_path = args.out_dir / "phase6_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    charts = generate_phase6_charts(
        rows=rows,
        hybrid_csv=args.out_dir / "encoder_decoder_sensitivity.csv",
        layer_csv=args.out_dir / "layer_sensitivity_ranking.csv",
        charts_dir=args.out_dir / "charts",
        pt_wer_pp=pt_wer_pp,
    )

    summary_path = args.out_dir / "phase6_summary.json"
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

    print(f"Phase 6 comparison saved to {csv_path} and {summary_path}")
    print(f"Charts generated: {len(charts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
