"""Generate structured comparison CSV and JSON between two benchmark summary.json files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_comparison(pt_acc: dict[str, Any], onnx_acc: dict[str, Any], pt_perf: dict[str, Any], onnx_perf: dict[str, Any]) -> dict[str, Any]:
    """Build PyTorch FP32 CPU vs ONNX FP32 CPU comparison metrics."""
    pt_wer_pp = float(pt_acc["accuracy"]["wer_percent"])
    onnx_wer_pp = float(onnx_acc["accuracy"]["wer_percent"])
    wer_diff_pp = round(onnx_wer_pp - pt_wer_pp, 4)

    return {
        "wer_parity_threshold_pp": 0.2,
        "wer_within_threshold": abs(wer_diff_pp) <= 0.2,
        "wer_diff_pp": wer_diff_pp,
        "accuracy_100_sample": {
            "pytorch_cpu": {
                "experiment_id": pt_acc["experiment_id"],
                "wer_percent": pt_wer_pp,
                "substitutions": pt_acc["accuracy"]["substitutions"],
                "deletions": pt_acc["accuracy"]["deletions"],
                "insertions": pt_acc["accuracy"]["insertions"],
                "aggregate_inference_rtf": pt_acc["accuracy"]["aggregate_inference_rtf"],
                "aggregate_end_to_end_rtf": pt_acc["accuracy"]["aggregate_end_to_end_rtf"],
                "inference_median_s": round(pt_acc["accuracy"]["inference_latency_stats"]["median_s"], 4),
                "end_to_end_median_s": round(pt_acc["accuracy"]["end_to_end_latency_stats"]["median_s"], 4),
                "rss_sampled_peak_mb": pt_acc["memory"]["rss_sampled_peak_mb"],
                "model_load_time_s": pt_acc["model_load_time_s"],
                "total_artifact_mb": pt_acc["model_artifact_sizes"]["total_artifact_mb"],
            },
            "onnx_cpu": {
                "experiment_id": onnx_acc["experiment_id"],
                "wer_percent": onnx_wer_pp,
                "substitutions": onnx_acc["accuracy"]["substitutions"],
                "deletions": onnx_acc["accuracy"]["deletions"],
                "insertions": onnx_acc["accuracy"]["insertions"],
                "aggregate_inference_rtf": onnx_acc["accuracy"]["aggregate_inference_rtf"],
                "aggregate_end_to_end_rtf": onnx_acc["accuracy"]["aggregate_end_to_end_rtf"],
                "inference_median_s": round(onnx_acc["accuracy"]["inference_latency_stats"]["median_s"], 4),
                "end_to_end_median_s": round(onnx_acc["accuracy"]["end_to_end_latency_stats"]["median_s"], 4),
                "rss_sampled_peak_mb": onnx_acc["memory"]["rss_sampled_peak_mb"],
                "model_load_time_s": onnx_acc["model_load_time_s"],
                "total_artifact_mb": onnx_acc["model_artifact_sizes"]["total_artifact_mb"],
            },
        },
        "performance_5_sample": {
            "pytorch_cpu": {
                "experiment_id": pt_perf["experiment_id"],
                "aggregate_inference_rtf": pt_perf["performance"]["aggregate_inference_rtf"],
                "aggregate_end_to_end_rtf": pt_perf["performance"]["aggregate_end_to_end_rtf"],
                "inference_median_s": round(pt_perf["performance"]["inference_latency_stats"]["median_s"], 4),
                "inference_p95_s": round(pt_perf["performance"]["inference_latency_stats"]["p95_s"], 4),
                "end_to_end_median_s": round(pt_perf["performance"]["end_to_end_latency_stats"]["median_s"], 4),
                "rss_sampled_peak_mb": pt_perf["memory"]["rss_sampled_peak_mb"],
            },
            "onnx_cpu": {
                "experiment_id": onnx_perf["experiment_id"],
                "aggregate_inference_rtf": onnx_perf["performance"]["aggregate_inference_rtf"],
                "aggregate_end_to_end_rtf": onnx_perf["performance"]["aggregate_end_to_end_rtf"],
                "inference_median_s": round(onnx_perf["performance"]["inference_latency_stats"]["median_s"], 4),
                "inference_p95_s": round(onnx_perf["performance"]["inference_latency_stats"]["p95_s"], 4),
                "end_to_end_median_s": round(onnx_perf["performance"]["end_to_end_latency_stats"]["median_s"], 4),
                "rss_sampled_peak_mb": onnx_perf["memory"]["rss_sampled_peak_mb"],
            },
        },
    }


def write_comparison(comparison: dict[str, Any], out_json: Path, out_csv: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    rows = []
    for scope, key in [("100_sample_accuracy", "accuracy_100_sample"), ("5_sample_performance", "performance_5_sample")]:
        for backend, metrics in comparison[key].items():
            row = {"scope": scope, "backend": backend}
            row.update(metrics)
            rows.append(row)

    all_fields: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in all_fields:
                all_fields.append(k)

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare PyTorch CPU vs ONNX CPU summaries.")
    parser.add_argument("--pt-acc", type=Path, required=True)
    parser.add_argument("--onnx-acc", type=Path, required=True)
    parser.add_argument("--pt-perf", type=Path, required=True)
    parser.add_argument("--onnx-perf", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/onnx_fp32/comparison_pt_vs_onnx_cpu.json")
    parser.add_argument("--out-csv", type=Path, default=REPO_ROOT / "results/onnx_fp32/comparison_pt_vs_onnx_cpu.csv")
    args = parser.parse_args()

    pt_acc = json.loads(args.pt_acc.read_text(encoding="utf-8"))
    onnx_acc = json.loads(args.onnx_acc.read_text(encoding="utf-8"))
    pt_perf = json.loads(args.pt_perf.read_text(encoding="utf-8"))
    onnx_perf = json.loads(args.onnx_perf.read_text(encoding="utf-8"))

    comp = build_comparison(pt_acc, onnx_acc, pt_perf, onnx_perf)
    write_comparison(comp, args.out_json, args.out_csv)
    print(f"Comparison written to {args.out_json} and {args.out_csv}")
    print(f"  WER diff (ONNX - PyTorch): {comp['wer_diff_pp']:+.4f} pp (within 0.2 pp: {comp['wer_within_threshold']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
