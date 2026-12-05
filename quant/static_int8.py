"""Phase 4: Static INT8 QDQ quantization with calibration, pre-processing, and decoder merging."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from optimum.onnx.graph_transformations import merge_decoders
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export.analyze_weights import _iter_subgraphs
from export.inspect_onnx import inspect_onnx_directory
from quant.calibration_reader import WhisperStreamingCalibrationReader


CALIBRATION_METHODS = {
    "MinMax": CalibrationMethod.MinMax,
    "Entropy": CalibrationMethod.Entropy,
    "Percentile": CalibrationMethod.Percentile,
}

QUANT_TYPES = {
    "QInt8": QuantType.QInt8,
    "QUInt8": QuantType.QUInt8,
}


def inspect_qdq_coverage(onnx_path: Path) -> dict[str, Any]:
    """Audit QDQ operators, INT8 initializers, scales/zero-points, and nested subgraphs."""
    model = onnx.load(str(onnx_path))

    dtype_bytes: dict[str, int] = {}
    dtype_counts: dict[str, int] = {}
    int8_init_count = 0
    int8_init_bytes = 0
    fp32_weight_bytes = 0
    scale_zp_count = 0

    subgraph_ops: dict[str, dict[str, int]] = {}
    total_qdq_ops = Counter()

    for sg_path, sg in _iter_subgraphs(model.graph):
        for init in sg.initializer:
            arr = numpy_helper.to_array(init)
            nbytes = int(arr.nbytes)
            dname = TensorProto.DataType.Name(init.data_type)
            dtype_bytes[dname] = dtype_bytes.get(dname, 0) + nbytes
            dtype_counts[dname] = dtype_counts.get(dname, 0) + 1

            if init.data_type in (TensorProto.INT8, TensorProto.UINT8):
                if "zero_point" in init.name.lower():
                    scale_zp_count += 1
                else:
                    int8_init_count += 1
                    int8_init_bytes += nbytes
            elif init.data_type == TensorProto.FLOAT:
                if "scale" in init.name.lower():
                    scale_zp_count += 1
                else:
                    fp32_weight_bytes += nbytes

        ops = Counter(node.op_type for node in sg.node)
        tracked = (
            "QuantizeLinear",
            "DequantizeLinear",
            "QLinearMatMul",
            "MatMulInteger",
            "MatMul",
            "Gemm",
            "Conv",
            "Softmax",
            "LayerNormalization",
        )
        subgraph_ops[sg_path] = {op: int(ops[op]) for op in tracked if ops.get(op, 0) > 0}
        for op in ("QuantizeLinear", "DequantizeLinear", "QLinearMatMul", "MatMulInteger", "QLinearConv"):
            if ops.get(op, 0) > 0:
                total_qdq_ops[op] += int(ops[op])

    total_wb = int8_init_bytes + fp32_weight_bytes
    cov_pct = round((int8_init_bytes / total_wb) * 100.0, 2) if total_wb else 0.0

    return {
        "file_name": onnx_path.name,
        "quantized_initializer_count": int8_init_count,
        "quantized_weight_bytes": int8_init_bytes,
        "remaining_fp32_weight_bytes": fp32_weight_bytes,
        "scale_and_zp_tensor_count": scale_zp_count,
        "int8_weight_byte_coverage_pct": cov_pct,
        "dtype_bytes": dtype_bytes,
        "dtype_counts": dtype_counts,
        "qdq_operator_counts": dict(total_qdq_ops),
        "subgraph_key_ops": subgraph_ops,
    }


def ensure_preprocessed_graphs(source_dir: Path, preproc_dir: Path, cfg: dict[str, Any]) -> Path:
    """Run quant_pre_process once and cache the pre-processed FP32 ONNX graphs."""
    pre_cfg = cfg.get("pre_process", {})
    if not pre_cfg.get("enabled", True):
        return source_dir

    preproc_dir.mkdir(parents=True, exist_ok=True)
    for name in ("encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"):
        src = source_dir / name
        dst = preproc_dir / name
        if not dst.is_file():
            print(f"Pre-processing {name} with quant_pre_process...")
            quant_pre_process(
                input_model_path=str(src),
                output_model_path=str(dst),
                skip_optimization=bool(pre_cfg.get("skip_optimization", False)),
                skip_onnx_shape=bool(pre_cfg.get("skip_onnx_shape", False)),
                skip_symbolic_shape=bool(pre_cfg.get("skip_symbolic_shape", False)),
            )
    return preproc_dir


def run_static_quantization(
    source_onnx_dir: Path,
    cache_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    sample_count: int,
    method_name: str,
    activation_type_name: str,
    op_types: list[str],
    cfg: dict[str, Any],
    attempt_merge: bool = True,
) -> dict[str, Any]:
    """Run streaming calibration + quantize_static on all 3 Whisper graphs."""
    t_start = time.perf_counter()

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:sample_count]
    if len(rows) < sample_count:
        raise ValueError(f"Manifest {manifest_path} has {len(rows)} rows, expected >= {sample_count}")

    preproc_dir = ensure_preprocessed_graphs(source_onnx_dir, cache_dir / "preprocessed_fp32", cfg)

    output_dir.mkdir(parents=True, exist_ok=True)
    for item in source_onnx_dir.iterdir():
        if item.is_file() and not item.name.endswith(".onnx"):
            shutil.copy2(item, output_dir / item.name)
    for stale in output_dir.glob("*.onnx"):
        stale.unlink()

    cal_method = CALIBRATION_METHODS[method_name]
    act_type = QUANT_TYPES[activation_type_name]
    weight_type = QUANT_TYPES[cfg.get("weight_type", "QInt8")]
    extra_options: dict[str, Any] = {
        "WeightSymmetric": True,
        "ActivationSymmetric": (act_type == QuantType.QInt8),
    }
    if method_name == "Percentile":
        extra_options["CalibPercentile"] = float(cfg.get("percentile_value", 99.99))

    graph_specs = [
        ("encoder_model.onnx", "encoder"),
        ("decoder_model.onnx", "decoder"),
        ("decoder_with_past_model.onnx", "decoder_with_past"),
    ]

    record_counts: dict[str, int] = {}
    past_stats: dict[str, Any] = {}

    for g_name, g_kind in graph_specs:
        in_onnx = preproc_dir / g_name
        out_onnx = output_dir / g_name
        reader = WhisperStreamingCalibrationReader(
            manifest_rows=rows,
            source_onnx_dir=source_onnx_dir,
            graph_kind=g_kind,
            max_cached_steps_per_utterance=int(cfg.get("max_cached_steps_per_utterance", 4)),
            max_new_tokens=int(cfg.get("max_new_tokens", 224)),
            cpu_threads=int(cfg.get("cpu_threads", 4)),
        )

        print(f"quantize_static ({method_name}, {activation_type_name}, utterances={len(rows)}): {g_name}")
        quantize_static(
            model_input=str(in_onnx),
            model_output=str(out_onnx),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=op_types,
            per_channel=bool(cfg.get("per_channel", True)),
            reduce_range=bool(cfg.get("reduce_range", False)),
            activation_type=act_type,
            weight_type=weight_type,
            calibrate_method=cal_method,
            extra_options=extra_options,
        )
        record_counts[g_kind] = reader.record_count
        if g_kind == "decoder_with_past":
            past_stats = {
                "decoder_position_min": min(reader.decoder_positions) if reader.decoder_positions else 0,
                "decoder_position_max": max(reader.decoder_positions) if reader.decoder_positions else 0,
                "cache_length_min": min(reader.cache_lengths) if reader.cache_lengths else 0,
                "cache_length_max": max(reader.cache_lengths) if reader.cache_lengths else 0,
            }

    merge_status = "not_attempted"
    merge_error: str | None = None
    dec_q = output_dir / "decoder_model.onnx"
    past_q = output_dir / "decoder_with_past_model.onnx"
    merged_q = output_dir / "decoder_model_merged.onnx"

    if attempt_merge and dec_q.is_file() and past_q.is_file():
        try:
            print(f"Attempting merge_decoders on QDQ decoders -> {merged_q.name}")
            merge_decoders(dec_q, past_q, save_path=merged_q, strict=False)
            # Verify ORT can actually load the merged QDQ model
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            _ = ort.InferenceSession(str(merged_q), opts, providers=["CPUExecutionProvider"])
            dec_q.unlink(missing_ok=True)
            past_q.unlink(missing_ok=True)
            merge_status = "merged_successfully"
        except Exception as exc:
            merged_q.unlink(missing_ok=True)
            merge_status = "merge_failed_kept_separate"
            merge_error = f"{type(exc).__name__}: {exc}"
            print(f"  merge_decoders/ORT load failed ({merge_error}); keeping separate QDQ decoders.")

    quant_time_s = time.perf_counter() - t_start
    coverage = [inspect_qdq_coverage(p) for p in sorted(output_dir.glob("*.onnx"))]
    inspection = inspect_onnx_directory(output_dir)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "calibration_utterances": sample_count,
        "encoder_records": record_counts.get("encoder", 0),
        "decoder_records": record_counts.get("decoder", 0),
        "decoder_with_past_records": record_counts.get("decoder_with_past", 0),
        "decoder_with_past_stats": past_stats,
        "calibration_method": method_name,
        "quant_format": "QDQ",
        "weight_type": cfg.get("weight_type", "QInt8"),
        "activation_type": activation_type_name,
        "per_channel": bool(cfg.get("per_channel", True)),
        "op_types_to_quantize": op_types,
        "extra_options": extra_options,
        "quantization_time_s": round(quant_time_s, 3),
        "merge_status": merge_status,
        "merge_error": merge_error,
        "coverage_per_graph": coverage,
        "graph_inspection": inspection,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Static INT8 QDQ quantization for Whisper ONNX.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/static_quantization.yaml")
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--method", choices=["MinMax", "Entropy", "Percentile"], default="MinMax")
    parser.add_argument("--activation-type", choices=["QInt8", "QUInt8"], default="QInt8")
    parser.add_argument("--include-conv", action="store_true")
    parser.add_argument("--tag", type=str, required=True, help="Output model/report tag name")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["static_quantization"]

    source_dir = REPO_ROOT / cfg["source_onnx_dir"]
    cache_dir = REPO_ROOT / cfg["calibration_cache_dir"]
    manifest_path = REPO_ROOT / f"data/manifests/calibration-{args.samples if args.samples in (50, 100, 200, 500) else 500}.csv"
    out_model_dir = REPO_ROOT / cfg["models_root"] / f"whisper-tiny-en-onnx-static-{args.tag}"
    out_report_path = REPO_ROOT / cfg["output_root"] / f"static_quant_{args.tag}.json"

    op_types = list(cfg["op_types_with_conv"] if args.include_conv else cfg["op_types_matmul_only"])

    report = run_static_quantization(
        source_onnx_dir=source_dir,
        cache_dir=cache_dir,
        manifest_path=manifest_path,
        output_dir=out_model_dir,
        sample_count=args.samples,
        method_name=args.method,
        activation_type_name=args.activation_type,
        op_types=op_types,
        cfg=cfg,
    )

    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    with out_report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[{args.tag}] Static INT8 complete in {report['quantization_time_s']}s -> {out_model_dir}")
    print(f"  Complete size: {report['graph_inspection']['complete_deployment_mb']:.2f} MB | merge={report['merge_status']}")
    for cov in report["coverage_per_graph"]:
        print(
            f"  {cov['file_name']}: int8={cov['quantized_weight_bytes']:,}B "
            f"fp32={cov['remaining_fp32_weight_bytes']:,}B ({cov['int8_weight_byte_coverage_pct']}%) "
            f"qdq={cov['qdq_operator_counts']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
