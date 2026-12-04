"""Inspect and validate exported ONNX graphs using ONNX and ONNX Runtime APIs."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import onnx
from onnx import TensorProto
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _elem_type_name(elem_type: int) -> str:
    try:
        return TensorProto.DataType.Name(elem_type)
    except Exception:
        return str(elem_type)


def _extract_value_info(vi: onnx.ValueInfoProto) -> dict[str, Any]:
    tensor_type = vi.type.tensor_type
    dims: list[Any] = []
    if tensor_type.HasField("shape"):
        for d in tensor_type.shape.dim:
            if d.HasField("dim_param") and d.dim_param:
                dims.append(d.dim_param)
            elif d.HasField("dim_value"):
                dims.append(int(d.dim_value))
            else:
                dims.append("?")
    return {
        "name": vi.name,
        "dtype": _elem_type_name(tensor_type.elem_type),
        "shape": dims,
    }


def _tensor_nbytes(tensor: onnx.TensorProto) -> int:
    if tensor.raw_data:
        return len(tensor.raw_data)
    dtype_sizes = {
        TensorProto.FLOAT: 4,
        TensorProto.FLOAT16: 2,
        TensorProto.DOUBLE: 8,
        TensorProto.INT64: 8,
        TensorProto.INT32: 4,
        TensorProto.INT8: 1,
        TensorProto.UINT8: 1,
        TensorProto.BOOL: 1,
    }
    numel = 1
    for d in tensor.dims:
        numel *= int(d)
    return numel * dtype_sizes.get(tensor.data_type, 4)


def inspect_single_onnx(onnx_path: Path) -> dict[str, Any]:
    """Inspect a single ONNX file for structure, operators, external data, and ORT loadability."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    graph = model.graph

    # Check external data references
    external_data_files: set[str] = set()
    initializer_bytes = 0
    for init in graph.initializer:
        if init.data_location == TensorProto.EXTERNAL:
            for entry in init.external_data:
                if entry.key == "location":
                    external_data_files.add(entry.value)
        else:
            initializer_bytes += _tensor_nbytes(init)

    op_counts = Counter(node.op_type for node in graph.node)
    domains = sorted({(node.domain or "ai.onnx") for node in graph.node})
    opsets = [{"domain": imp.domain or "ai.onnx", "version": int(imp.version)} for imp in model.opset_import]

    # ONNX checker
    checker_ok = True
    checker_error: str | None = None
    try:
        onnx.checker.check_model(str(onnx_path))
    except Exception as exc:
        checker_ok = False
        checker_error = f"{type(exc).__name__}: {exc}"

    # ONNX Runtime session initialization
    ort_ok = True
    ort_error: str | None = None
    try:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        _ = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    except Exception as exc:
        ort_ok = False
        ort_error = f"{type(exc).__name__}: {exc}"

    key_ops = {
        op: int(op_counts.get(op, 0))
        for op in ["MatMul", "Gemm", "Conv", "Softmax", "LayerNormalization", "SimplifiedLayerNormalization", "Attention", "MultiHeadAttention"]
        if op_counts.get(op, 0) > 0
    }

    return {
        "file_name": onnx_path.name,
        "file_size_bytes": onnx_path.stat().st_size,
        "file_size_mb": round(onnx_path.stat().st_size / 1e6, 4),
        "sha256": sha256_file(onnx_path),
        "ir_version": int(model.ir_version),
        "producer_name": model.producer_name,
        "producer_version": model.producer_version,
        "opsets": opsets,
        "operator_domains": domains,
        "inputs": [_extract_value_info(vi) for vi in graph.input],
        "outputs": [_extract_value_info(vi) for vi in graph.output],
        "initializer_count": len(graph.initializer),
        "initializer_storage_bytes": int(initializer_bytes),
        "initializer_storage_mb": round(initializer_bytes / 1e6, 4),
        "node_count": len(graph.node),
        "operator_counts": dict(sorted(op_counts.items())),
        "key_operator_counts": key_ops,
        "external_data_files": sorted(external_data_files),
        "onnx_checker_passed": checker_ok,
        "onnx_checker_error": checker_error,
        "ort_session_init_passed": ort_ok,
        "ort_session_init_error": ort_error,
    }


def inspect_onnx_directory(model_dir: Path) -> dict[str, Any]:
    onnx_files = sorted(model_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx files found in {model_dir}")

    graphs = [inspect_single_onnx(p) for p in onnx_files]
    total_onnx_bytes = sum(g["file_size_bytes"] for g in graphs)
    supporting_bytes = sum(
        p.stat().st_size for p in model_dir.rglob("*") if p.is_file() and not p.name.endswith(".onnx")
    )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_dir": str(model_dir),
        "onnx_graph_count": len(graphs),
        "total_onnx_bytes": total_onnx_bytes,
        "total_onnx_mb": round(total_onnx_bytes / 1e6, 4),
        "supporting_assets_bytes": supporting_bytes,
        "supporting_assets_mb": round(supporting_bytes / 1e6, 4),
        "complete_deployment_bytes": total_onnx_bytes + supporting_bytes,
        "complete_deployment_mb": round((total_onnx_bytes + supporting_bytes) / 1e6, 4),
        "graphs": graphs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect and validate exported ONNX graphs.")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models/whisper-tiny-en-onnx-fp32")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/onnx_fp32/graph_inspection.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_dir = args.model_dir if args.model_dir.is_absolute() else (REPO_ROOT / args.model_dir)
    output_path = args.output if args.output.is_absolute() else (REPO_ROOT / args.output)

    report = inspect_onnx_directory(model_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Graph inspection written to {output_path}")
    for g in report["graphs"]:
        print(
            f"  {g['file_name']}: {g['file_size_mb']:.2f} MB | IR={g['ir_version']} | "
            f"opsets={g['opsets']} | nodes={g['node_count']} | "
            f"checker={g['onnx_checker_passed']} | ort_init={g['ort_session_init_passed']}"
        )
        print(f"    key_ops={g['key_operator_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
