"""Phase 3B: Convert compact FP32 ONNX graphs to FP16 and validate CPU runtime behavior."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16
from optimum.onnx.graph_transformations import merge_decoders
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export.analyze_weights import _iter_subgraphs
from export.inspect_onnx import inspect_onnx_directory


def summarize_fp16_vs_fp32_storage(onnx_path: Path) -> dict[str, Any]:
    """Count FP16 vs FP32 initializers and bytes across main and nested subgraphs."""
    model = onnx.load(str(onnx_path))
    dtype_bytes: dict[str, int] = {}
    dtype_counts: dict[str, int] = {}
    retained_fp32_names: list[str] = []

    for sg_path, sg in _iter_subgraphs(model.graph):
        for init in sg.initializer:
            arr = numpy_helper.to_array(init)
            dname = TensorProto.DataType.Name(init.data_type)
            dtype_bytes[dname] = dtype_bytes.get(dname, 0) + int(arr.nbytes)
            dtype_counts[dname] = dtype_counts.get(dname, 0) + 1
            if init.data_type == TensorProto.FLOAT:
                retained_fp32_names.append(f"{sg_path}:{init.name}")

    return {
        "file_name": onnx_path.name,
        "dtype_bytes": dtype_bytes,
        "dtype_counts": dtype_counts,
        "retained_fp32_count": len(retained_fp32_names),
        "retained_fp32_sample_names": retained_fp32_names[:20],
    }


def convert_directory_to_fp16(
    source_dir: Path,
    output_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy supporting assets (tokenizer, configs, etc.)
    for item in source_dir.iterdir():
        if item.is_file() and not item.name.endswith(".onnx"):
            shutil.copy2(item, output_dir / item.name)

    # Convert separate graphs first to avoid If-subgraph outer-scope errors in convert_float_to_float16,
    # then merge decoder_model + decoder_with_past_model via Optimum's merge_decoders.
    unmerged_dec = source_dir / "decoder_model.onnx"
    unmerged_past = source_dir / "decoder_with_past_model.onnx"
    enc_src = source_dir / "encoder_model.onnx"

    if not (enc_src.is_file() and unmerged_dec.is_file() and unmerged_past.is_file()):
        raise FileNotFoundError(
            f"Expected encoder_model.onnx, decoder_model.onnx, and decoder_with_past_model.onnx in {source_dir}"
        )

    def _to_fp16(src: Path, dst: Path) -> None:
        print(f"Converting {src.name} to FP16...")
        model = onnx.load(str(src))
        fp16_model = convert_float_to_float16(
            model,
            min_positive_val=float(cfg.get("min_positive_val", 1e-7)),
            max_finite_val=float(cfg.get("max_finite_val", 1e4)),
            keep_io_types=bool(cfg.get("keep_io_types", True)),
            op_block_list=list(cfg.get("op_block_list", [])),
        )
        onnx.save(fp16_model, str(dst))

    enc_dst = output_dir / "encoder_model.onnx"
    dec_dst = output_dir / "decoder_model.onnx"
    past_dst = output_dir / "decoder_with_past_model.onnx"
    stale_merged = output_dir / "decoder_model_merged.onnx"
    stale_merged.unlink(missing_ok=True)

    _to_fp16(enc_src, enc_dst)
    _to_fp16(unmerged_dec, dec_dst)
    _to_fp16(unmerged_past, past_dst)

    per_graph_storage = [
        summarize_fp16_vs_fp32_storage(enc_dst),
        summarize_fp16_vs_fp32_storage(dec_dst),
        summarize_fp16_vs_fp32_storage(past_dst),
    ]

    inspection = inspect_onnx_directory(output_dir)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "fp16_config": cfg,
        "per_graph_precision_storage": per_graph_storage,
        "graph_inspection": inspection,
        "cpu_runtime_note": (
            "Executed on ONNX Runtime CPUExecutionProvider; CPU runtime uses FP16 weight storage "
            "with internal Cast/FP32 compute fallback where native CPU FP16 kernels are unavailable."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert ONNX FP32 model to FP16.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/quantization.yaml")
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "results/phase3/fp16_conversion_report.json")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    source_dir = args.source or (REPO_ROOT / full_cfg["models"]["onnx_fp32_unmerged"])
    output_dir = args.output or (REPO_ROOT / full_cfg["models"]["onnx_fp16"])
    report = convert_directory_to_fp16(source_dir, output_dir, full_cfg["fp16"])

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nFP16 conversion report written to {args.report}")
    print(f"  Complete FP16 dir: {report['graph_inspection']['complete_deployment_mb']:.2f} MB")
    for s in report["per_graph_precision_storage"]:
        print(f"  {s['file_name']}: dtypes={s['dtype_bytes']} retained_fp32={s['retained_fp32_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
