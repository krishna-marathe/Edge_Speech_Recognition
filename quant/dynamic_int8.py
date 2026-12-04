"""Phase 3C: Dynamic INT8 quantization (per-tensor & per-channel) with subgraph coverage audit."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import onnx
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.onnx.graph_transformations import merge_decoders
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export.analyze_weights import _iter_subgraphs
from export.inspect_onnx import inspect_onnx_directory


def inspect_quantization_coverage(onnx_path: Path) -> dict[str, Any]:
    """Audit quantized vs FP32 initializers and INT8 operators across all subgraphs."""
    model = onnx.load(str(onnx_path))

    dtype_bytes: dict[str, int] = {}
    dtype_counts: dict[str, int] = {}
    quantized_init_count = 0
    scale_zp_count = 0
    fp32_init_bytes = 0
    int8_init_bytes = 0

    subgraph_op_counts: dict[str, dict[str, int]] = {}
    total_int8_ops = Counter()

    for sg_path, sg in _iter_subgraphs(model.graph):
        for init in sg.initializer:
            arr = numpy_helper.to_array(init)
            nbytes = int(arr.nbytes)
            dname = TensorProto.DataType.Name(init.data_type)
            dtype_bytes[dname] = dtype_bytes.get(dname, 0) + nbytes
            dtype_counts[dname] = dtype_counts.get(dname, 0) + 1

            if init.data_type in (TensorProto.INT8, TensorProto.UINT8):
                quantized_init_count += 1
                int8_init_bytes += nbytes
            elif init.data_type == TensorProto.FLOAT:
                if init.name.endswith("_scale") or "scale" in init.name.lower():
                    scale_zp_count += 1
                else:
                    fp32_init_bytes += nbytes
            elif "zero_point" in init.name.lower():
                scale_zp_count += 1

        ops = Counter(node.op_type for node in sg.node)
        subgraph_op_counts[sg_path] = {
            op: int(ops[op])
            for op in ("MatMulInteger", "DynamicQuantizeLinear", "MatMul", "Gemm", "Conv", "Softmax", "LayerNormalization")
            if ops.get(op, 0) > 0
        }
        for op in ("MatMulInteger", "DynamicQuantizeLinear", "ConvInteger"):
            if ops.get(op, 0) > 0:
                total_int8_ops[op] += int(ops[op])

    total_weight_bytes = int8_init_bytes + fp32_init_bytes
    byte_coverage_pct = round((int8_init_bytes / total_weight_bytes) * 100.0, 2) if total_weight_bytes else 0.0

    return {
        "file_name": onnx_path.name,
        "quantized_initializer_count": quantized_init_count,
        "quantized_weight_bytes": int8_init_bytes,
        "remaining_fp32_weight_bytes": fp32_init_bytes,
        "scale_and_zp_tensor_count": scale_zp_count,
        "int8_weight_byte_coverage_pct": byte_coverage_pct,
        "dtype_bytes": dtype_bytes,
        "dtype_counts": dtype_counts,
        "int8_operator_counts": dict(total_int8_ops),
        "subgraph_key_ops": subgraph_op_counts,
    }


def quantize_directory_dynamic_int8(
    source_dir: Path,
    output_dir: Path,
    per_channel: bool,
    op_types_to_quantize: list[str],
    extra_options: dict[str, Any],
    attempt_merge: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in source_dir.iterdir():
        if item.is_file() and not item.name.endswith(".onnx"):
            shutil.copy2(item, output_dir / item.name)

    # Remove any stale .onnx files before generating fresh ones
    for stale in output_dir.glob("*.onnx"):
        stale.unlink()

    for onnx_path in sorted(source_dir.glob("*.onnx")):
        out_path = output_dir / onnx_path.name
        print(f"Dynamic INT8 (per_channel={per_channel}): {onnx_path.name} -> {out_path}")
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(out_path),
            op_types_to_quantize=op_types_to_quantize,
            per_channel=per_channel,
            reduce_range=False,
            weight_type=QuantType.QInt8,
            extra_options=extra_options,
        )

    merge_status = "not_attempted"
    merge_error: str | None = None
    dec_q = output_dir / "decoder_model.onnx"
    past_q = output_dir / "decoder_with_past_model.onnx"
    merged_q = output_dir / "decoder_model_merged.onnx"

    if attempt_merge and dec_q.is_file() and past_q.is_file():
        try:
            print(f"Attempting merge_decoders on quantized INT8 decoders -> {merged_q.name}")
            merge_decoders(dec_q, past_q, save_path=merged_q, strict=False)
            dec_q.unlink(missing_ok=True)
            past_q.unlink(missing_ok=True)
            merge_status = "merged_successfully"
        except Exception as exc:
            merged_q.unlink(missing_ok=True)
            merge_status = "merge_failed_kept_separate"
            merge_error = f"{type(exc).__name__}: {exc}"
            print(f"  merge_decoders failed ({merge_error}); keeping separate quantized decoders.")

    coverage_reports = [inspect_quantization_coverage(p) for p in sorted(output_dir.glob("*.onnx"))]
    inspection = inspect_onnx_directory(output_dir)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "per_channel": per_channel,
        "weight_type": "QuantType.QInt8",
        "op_types_to_quantize": op_types_to_quantize,
        "extra_options": extra_options,
        "merge_status": merge_status,
        "merge_error": merge_error,
        "coverage_per_graph": coverage_reports,
        "graph_inspection": inspection,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Dynamic INT8 quantization for ONNX Whisper.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/quantization.yaml")
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--mode", choices=["per_tensor", "per_channel", "both"], default="both")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    qcfg = full_cfg["dynamic_int8"]
    source_dir = args.source or (REPO_ROOT / full_cfg["models"]["onnx_fp32_unmerged"])
    out_root = REPO_ROOT / full_cfg["phase3"]["output_dir"]
    out_root.mkdir(parents=True, exist_ok=True)

    modes = ["per_tensor", "per_channel"] if args.mode == "both" else [args.mode]
    for m in modes:
        per_channel = (m == "per_channel")
        out_dir = REPO_ROOT / full_cfg["models"][f"onnx_int8_{m}"]
        report = quantize_directory_dynamic_int8(
            source_dir=source_dir,
            output_dir=out_dir,
            per_channel=per_channel,
            op_types_to_quantize=list(qcfg["op_types_to_quantize"]),
            extra_options=dict(qcfg.get("extra_options", {})),
        )
        report_path = out_root / f"dynamic_int8_{m}_report.json"
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"\n[{m}] Complete dir: {report['graph_inspection']['complete_deployment_mb']:.2f} MB -> {report_path}")
        for cov in report["coverage_per_graph"]:
            print(
                f"  {cov['file_name']}: int8={cov['quantized_weight_bytes']:,}B "
                f"fp32={cov['remaining_fp32_weight_bytes']:,}B ({cov['int8_weight_byte_coverage_pct']}% byte coverage) "
                f"ops={cov['int8_operator_counts']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
