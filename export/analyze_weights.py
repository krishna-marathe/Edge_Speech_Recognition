"""Analyze ONNX initializers, weight duplication, tied weights, constants, and nested subgraphs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _dtype_name(elem_type: int) -> str:
    try:
        return TensorProto.DataType.Name(elem_type)
    except Exception:
        return str(elem_type)


def _tensor_content_hash(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(str(arr.shape).encode("utf-8"))
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _iter_subgraphs(graph: onnx.GraphProto, prefix: str = "main"):
    """Yield (graph_path, GraphProto) recursively including If/Loop subgraphs."""
    yield prefix, graph
    for idx, node in enumerate(graph.node):
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH and attr.HasField("g"):
                yield from _iter_subgraphs(attr.g, f"{prefix}/{node.op_type}#{idx}.{attr.name}")
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for g_i, sub_g in enumerate(attr.graphs):
                    yield from _iter_subgraphs(sub_g, f"{prefix}/{node.op_type}#{idx}.{attr.name}[{g_i}]")


def analyze_onnx_directory(model_dir: Path) -> dict[str, Any]:
    onnx_files = sorted(model_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx files found in {model_dir}")

    per_graph: dict[str, Any] = {}
    # content_hash -> list of (graph_file, subgraph_path, tensor_name, nbytes, shape, dtype)
    global_hashes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    # Also check 2D transpose equivalence: hash(arr.T) -> occurrences
    transpose_hashes: dict[str, list[dict[str, Any]]] = defaultdict(list)

    total_initializer_bytes = 0
    total_initializer_count = 0

    for onnx_path in onnx_files:
        model = onnx.load(str(onnx_path))
        subgraphs_info: list[dict[str, Any]] = []
        file_init_bytes = 0
        file_init_count = 0
        file_dtype_bytes: dict[str, int] = defaultdict(int)
        file_dtype_counts: dict[str, int] = defaultdict(int)
        large_constants: list[dict[str, Any]] = []
        within_file_hashes: dict[str, list[str]] = defaultdict(list)

        for sg_path, sg in _iter_subgraphs(model.graph):
            sg_init_bytes = 0
            for init in sg.initializer:
                arr = numpy_helper.to_array(init)
                nbytes = int(arr.nbytes)
                dtype_str = _dtype_name(init.data_type)
                c_hash = _tensor_content_hash(arr)

                file_init_bytes += nbytes
                file_init_count += 1
                sg_init_bytes += nbytes
                file_dtype_bytes[dtype_str] += nbytes
                file_dtype_counts[dtype_str] += 1
                within_file_hashes[c_hash].append(f"{sg_path}:{init.name}")

                entry = {
                    "file": onnx_path.name,
                    "subgraph": sg_path,
                    "name": init.name,
                    "nbytes": nbytes,
                    "shape": list(arr.shape),
                    "dtype": dtype_str,
                }
                global_hashes[c_hash].append(entry)

                if arr.ndim == 2 and nbytes >= 1024:
                    t_hash = _tensor_content_hash(np.ascontiguousarray(arr.T))
                    transpose_hashes[t_hash].append(entry)

            # Inspect Constant nodes >= 1024 bytes
            for node in sg.node:
                if node.op_type == "Constant":
                    for attr in node.attribute:
                        if attr.type == onnx.AttributeProto.TENSOR and attr.HasField("t"):
                            c_arr = numpy_helper.to_array(attr.t)
                            if c_arr.nbytes >= 1024:
                                large_constants.append(
                                    {
                                        "subgraph": sg_path,
                                        "node_name": node.name or "(unnamed)",
                                        "output": list(node.output),
                                        "nbytes": int(c_arr.nbytes),
                                        "shape": list(c_arr.shape),
                                        "dtype": str(c_arr.dtype),
                                    }
                                )

            subgraphs_info.append(
                {
                    "subgraph_path": sg_path,
                    "initializer_count": len(sg.initializer),
                    "initializer_bytes": sg_init_bytes,
                    "node_count": len(sg.node),
                }
            )

        within_dups = [
            {"content_hash": h, "names": names}
            for h, names in within_file_hashes.items()
            if len(names) > 1
        ]

        total_initializer_bytes += file_init_bytes
        total_initializer_count += file_init_count

        per_graph[onnx_path.name] = {
            "file_size_bytes": onnx_path.stat().st_size,
            "initializer_count": file_init_count,
            "initializer_bytes": file_init_bytes,
            "dtype_bytes": dict(file_dtype_bytes),
            "dtype_counts": dict(file_dtype_counts),
            "subgraph_count": len(subgraphs_info),
            "subgraphs": subgraphs_info,
            "within_graph_duplicates": within_dups,
            "large_constant_nodes_ge_1kb": large_constants,
        }

    unique_bytes = sum(items[0]["nbytes"] for items in global_hashes.values())
    duplicated_bytes = total_initializer_bytes - unique_bytes

    cross_graph_dups = []
    for h, items in global_hashes.items():
        files_involved = sorted({it["file"] for it in items})
        if len(files_involved) > 1:
            cross_graph_dups.append(
                {
                    "content_hash": h,
                    "nbytes_each": items[0]["nbytes"],
                    "wasted_bytes": items[0]["nbytes"] * (len(items) - 1),
                    "shape": items[0]["shape"],
                    "dtype": items[0]["dtype"],
                    "occurrences": items,
                }
            )
    cross_graph_dups.sort(key=lambda x: x["wasted_bytes"], reverse=True)

    # Check tied-weight / transpose matches (e.g., embed_tokens vs lm_head / proj_out)
    tied_or_transposed = []
    for h, items in global_hashes.items():
        if h in transpose_hashes:
            t_items = transpose_hashes[h]
            # Avoid trivial symmetric square-matrix self-matches if name is identical
            pairs = [
                (a, b)
                for a in items
                for b in t_items
                if (a["file"], a["name"]) != (b["file"], b["name"])
            ]
            if pairs:
                tied_or_transposed.append(
                    {
                        "nbytes": items[0]["nbytes"],
                        "original": {"file": pairs[0][0]["file"], "name": pairs[0][0]["name"], "shape": pairs[0][0]["shape"]},
                        "transposed": {"file": pairs[0][1]["file"], "name": pairs[0][1]["name"], "shape": pairs[0][1]["shape"]},
                    }
                )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_dir": str(model_dir),
        "summary": {
            "total_onnx_files": len(onnx_files),
            "total_initializer_count": total_initializer_count,
            "total_initializer_bytes": total_initializer_bytes,
            "unique_initializer_count": len(global_hashes),
            "unique_initializer_bytes": unique_bytes,
            "duplicated_initializer_bytes": duplicated_bytes,
            "duplication_ratio_pct": round((duplicated_bytes / total_initializer_bytes) * 100.0, 2) if total_initializer_bytes else 0.0,
            "cross_graph_duplicate_tensor_count": len(cross_graph_dups),
        },
        "per_graph": per_graph,
        "top_cross_graph_duplicates": cross_graph_dups[:25],
        "tied_or_transposed_weights": tied_or_transposed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze ONNX weight duplication and subgraphs.")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models/whisper-tiny-en-onnx-fp32")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/phase3/weight_duplication_analysis.json")
    args = parser.parse_args()

    report = analyze_onnx_directory(args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    s = report["summary"]
    print(f"Weight analysis written to {args.output}")
    print(f"  Total initializers: {s['total_initializer_count']} ({s['total_initializer_bytes']:,} bytes)")
    print(f"  Unique initializers: {s['unique_initializer_count']} ({s['unique_initializer_bytes']:,} bytes)")
    print(f"  Duplicated storage: {s['duplicated_initializer_bytes']:,} bytes ({s['duplication_ratio_pct']}%)")
    print(f"  Tied/transposed matches: {len(report['tied_or_transposed_weights'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
