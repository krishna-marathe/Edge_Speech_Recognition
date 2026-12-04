"""Build compact FP32 ONNX baseline using Optimum decoder merging (no_post_process=False)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from optimum.exporters.onnx import main_export

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export.analyze_weights import analyze_onnx_directory
from export.inspect_onnx import inspect_onnx_directory


def main() -> int:
    parser = argparse.ArgumentParser(description="Export compact merged-decoder FP32 ONNX baseline.")
    parser.add_argument("--source", type=Path, default=REPO_ROOT / "models/whisper-tiny-en-fp32")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "models/whisper-tiny-en-onnx-fp32-compact")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "results/phase3/compact_fp32_optimization.json")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Exporting compact FP32 ONNX (no_post_process=False): {args.source} -> {args.output}")

    main_export(
        model_name_or_path=str(args.source),
        output=args.output,
        task="automatic-speech-recognition-with-past",
        device="cpu",
        dtype="fp32",
        no_post_process=False,
        monolith=False,
        optimize=None,
        framework="pt",
        local_files_only=True,
        do_validation=True,
        slim=False,
    )

    # Remove redundant unmerged decoder files if Optimum produced decoder_model_merged.onnx
    merged_path = args.output / "decoder_model_merged.onnx"
    if merged_path.is_file():
        for redundant in ("decoder_model.onnx", "decoder_with_past_model.onnx"):
            p = args.output / redundant
            if p.is_file():
                p.unlink()

    graph_report = inspect_onnx_directory(args.output)
    weight_report = analyze_onnx_directory(args.output)

    unmerged_dir = REPO_ROOT / "models/whisper-tiny-en-onnx-fp32"
    unmerged_bytes = sum(p.stat().st_size for p in unmerged_dir.rglob("*") if p.is_file()) if unmerged_dir.is_dir() else 0
    compact_bytes = graph_report["complete_deployment_bytes"]

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_model_dir": str(args.source),
        "compact_model_dir": str(args.output),
        "unmerged_complete_bytes": unmerged_bytes,
        "compact_complete_bytes": compact_bytes,
        "bytes_saved_vs_unmerged": unmerged_bytes - compact_bytes,
        "reduction_pct_vs_unmerged": round(((unmerged_bytes - compact_bytes) / unmerged_bytes) * 100.0, 2) if unmerged_bytes else 0.0,
        "graph_inspection": graph_report,
        "weight_analysis_summary": weight_report["summary"],
        "per_graph_subgraphs": {
            k: v["subgraphs"] for k, v in weight_report["per_graph"].items()
        },
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nCompact FP32 report written to {args.report}")
    print(f"  Unmerged dir: {unmerged_bytes:,} bytes -> Compact dir: {compact_bytes:,} bytes (-{report['reduction_pct_vs_unmerged']}%)")
    for g in graph_report["graphs"]:
        print(f"  {g['file_name']}: {g['file_size_bytes']:,} bytes | checker={g['onnx_checker_passed']} | ort_init={g['ort_session_init_passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
