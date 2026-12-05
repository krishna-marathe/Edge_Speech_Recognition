"""Phase 6E: Compress FP32 embed_tokens.weight in ONNX merged decoder (FP16, INT8, packed INT4)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export.analyze_weights import _iter_subgraphs
from export.inspect_onnx import inspect_onnx_directory


def quantize_embedding_int8_per_row(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization of [V, D] float32 embedding table."""
    w = np.asarray(weights, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=1, keepdims=True)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales), -127, 127).astype(np.int8)
    return q, scales


def quantize_embedding_int4_packed_per_row(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT4 quantization packed 2 values/byte into UINT8 [V, D//2]."""
    w = np.asarray(weights, dtype=np.float32)
    if w.shape[1] % 2 != 0:
        raise ValueError(f"Embedding hidden dim {w.shape[1]} must be even for INT4 packing.")
    max_abs = np.max(np.abs(w), axis=1, keepdims=True)
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float32)
    q_signed = np.clip(np.round(w / scales), -8, 7).astype(np.int32)
    # Offset by +8 to [0, 15] unsigned 4-bit
    q_u4 = (q_signed + 8).astype(np.uint8)
    even = q_u4[:, 0::2]
    odd = q_u4[:, 1::2]
    packed = ((odd << 4) | even).astype(np.uint8)
    return packed, scales


def dequantize_embedding_int4_packed(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Reference numpy unpack & dequantize for numerical verification."""
    even = (packed & 0x0F).astype(np.int32) - 8
    odd = ((packed >> 4) & 0x0F).astype(np.int32) - 8
    unpacked = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
    unpacked[:, 0::2] = even
    unpacked[:, 1::2] = odd
    return unpacked * scales


def _find_embed_initializer(graph: onnx.GraphProto) -> tuple[int, onnx.TensorProto]:
    for idx, init in enumerate(graph.initializer):
        if "embed_tokens.weight" in init.name:
            return idx, init
    raise RuntimeError("Could not find embed_tokens.weight initializer in main graph.")


def compress_decoder_embedding(
    src_onnx: Path,
    dst_onnx: Path,
    mode: str,
) -> dict[str, Any]:
    """Rewrite merged decoder ONNX graph to use compressed row-wise Gather embeddings."""
    if mode not in {"fp16", "int8", "int4"}:
        raise ValueError(f"Unsupported embedding compression mode: {mode}")

    model = onnx.load(str(src_onnx))
    main_graph = model.graph
    init_idx, embed_init = _find_embed_initializer(main_graph)
    embed_name = embed_init.name
    orig_w = numpy_helper.to_array(embed_init).astype(np.float32, copy=False)
    orig_bytes = int(orig_w.nbytes)
    vocab_size, hidden_dim = orig_w.shape

    # Remove original FP32 embedding initializer
    del main_graph.initializer[init_idx]

    if mode == "fp16":
        w_fp16 = orig_w.astype(np.float16)
        new_init = numpy_helper.from_array(w_fp16, name=f"{embed_name}_fp16")
        main_graph.initializer.append(new_init)
        compressed_bytes = int(w_fp16.nbytes)
        recon_w = w_fp16.astype(np.float32)
    elif mode == "int8":
        q_int8, scales = quantize_embedding_int8_per_row(orig_w)
        main_graph.initializer.append(numpy_helper.from_array(q_int8, name=f"{embed_name}_int8"))
        main_graph.initializer.append(numpy_helper.from_array(scales, name=f"{embed_name}_scales"))
        compressed_bytes = int(q_int8.nbytes + scales.nbytes)
        recon_w = q_int8.astype(np.float32) * scales
    else:  # int4
        packed_u8, scales = quantize_embedding_int4_packed_per_row(orig_w)
        main_graph.initializer.append(numpy_helper.from_array(packed_u8, name=f"{embed_name}_int4_packed"))
        main_graph.initializer.append(numpy_helper.from_array(scales, name=f"{embed_name}_scales"))
        # Constants for INT4 row-wise unpacking in ai.onnx opset 18
        main_graph.initializer.append(numpy_helper.from_array(np.array(16, dtype=np.int32), name="embed_u4_radix"))
        main_graph.initializer.append(numpy_helper.from_array(np.array(8, dtype=np.int32), name="embed_u4_offset"))
        main_graph.initializer.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), name="embed_u4_unsq_axis"))
        main_graph.initializer.append(numpy_helper.from_array(np.array([0, 0, hidden_dim], dtype=np.int64), name="embed_u4_target_shape"))
        compressed_bytes = int(packed_u8.nbytes + scales.nbytes)
        recon_w = dequantize_embedding_int4_packed(packed_u8, scales)

    # Reconstruction numerical error on embedding matrix
    diff = np.abs(orig_w - recon_w)
    rmse = float(np.sqrt(np.mean((orig_w - recon_w) ** 2)))
    max_err = float(np.max(diff))

    # Rewrite Gather consumers across all subgraphs (then_branch, else_branch)
    rewritten_count = 0
    for sg_path, sg in _iter_subgraphs(main_graph):
        new_nodes: list[onnx.NodeProto] = []
        tag = sg_path.replace("/", "_").replace("#", "_").replace(".", "_")
        for n_idx, node in enumerate(sg.node):
            if node.op_type == "Gather" and len(node.input) >= 2 and node.input[0] == embed_name:
                ids_name = node.input[1]
                out_name = node.output[0]
                prefix = f"{tag}_{n_idx}"
                rewritten_count += 1

                if mode == "fp16":
                    g_out = f"{prefix}_gather_fp16"
                    new_nodes.append(helper.make_node("Gather", [f"{embed_name}_fp16", ids_name], [g_out], axis=0))
                    new_nodes.append(helper.make_node("Cast", [g_out], [out_name], to=TensorProto.FLOAT))
                elif mode == "int8":
                    g_q = f"{prefix}_gather_int8"
                    g_f = f"{prefix}_cast_fp32"
                    g_s = f"{prefix}_gather_scales"
                    new_nodes.append(helper.make_node("Gather", [f"{embed_name}_int8", ids_name], [g_q], axis=0))
                    new_nodes.append(helper.make_node("Cast", [g_q], [g_f], to=TensorProto.FLOAT))
                    new_nodes.append(helper.make_node("Gather", [f"{embed_name}_scales", ids_name], [g_s], axis=0))
                    new_nodes.append(helper.make_node("Mul", [g_f, g_s], [out_name]))
                else:  # int4 packed row-wise unpack
                    g_pk = f"{prefix}_gather_packed"
                    g_i32 = f"{prefix}_cast_i32"
                    low_i32 = f"{prefix}_low_i32"
                    high_i32 = f"{prefix}_high_i32"
                    low_u = f"{prefix}_low_unsq"
                    high_u = f"{prefix}_high_unsq"
                    cat_u = f"{prefix}_concat"
                    flat_i32 = f"{prefix}_reshape_i32"
                    sub_i32 = f"{prefix}_sub_offset"
                    cast_f = f"{prefix}_cast_fp32"
                    g_s = f"{prefix}_gather_scales"

                    new_nodes.append(helper.make_node("Gather", [f"{embed_name}_int4_packed", ids_name], [g_pk], axis=0))
                    new_nodes.append(helper.make_node("Cast", [g_pk], [g_i32], to=TensorProto.INT32))
                    new_nodes.append(helper.make_node("Mod", [g_i32, "embed_u4_radix"], [low_i32]))
                    new_nodes.append(helper.make_node("Div", [g_i32, "embed_u4_radix"], [high_i32]))
                    new_nodes.append(helper.make_node("Unsqueeze", [low_i32, "embed_u4_unsq_axis"], [low_u]))
                    new_nodes.append(helper.make_node("Unsqueeze", [high_i32, "embed_u4_unsq_axis"], [high_u]))
                    new_nodes.append(helper.make_node("Concat", [low_u, high_u], [cat_u], axis=-1))
                    new_nodes.append(helper.make_node("Reshape", [cat_u, "embed_u4_target_shape"], [flat_i32]))
                    new_nodes.append(helper.make_node("Sub", [flat_i32, "embed_u4_offset"], [sub_i32]))
                    new_nodes.append(helper.make_node("Cast", [sub_i32], [cast_f], to=TensorProto.FLOAT))
                    new_nodes.append(helper.make_node("Gather", [f"{embed_name}_scales", ids_name], [g_s], axis=0))
                    new_nodes.append(helper.make_node("Mul", [cast_f, g_s], [out_name]))
            else:
                new_nodes.append(node)

        del sg.node[:]
        sg.node.extend(new_nodes)

    if rewritten_count == 0:
        raise RuntimeError(f"No Gather consumers found for {embed_name}.")

    onnx.save(model, str(dst_onnx))
    onnx.checker.check_model(str(dst_onnx))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    _ = ort.InferenceSession(str(dst_onnx), opts, providers=["CPUExecutionProvider"])

    return {
        "mode": mode,
        "vocab_size": vocab_size,
        "hidden_dim": hidden_dim,
        "original_embedding_bytes": orig_bytes,
        "compressed_embedding_bytes": compressed_bytes,
        "embedding_savings_bytes": orig_bytes - compressed_bytes,
        "rewritten_gather_nodes": rewritten_count,
        "reconstruction_rmse": rmse,
        "reconstruction_max_abs_err": max_err,
        "decoder_file_size_bytes": dst_onnx.stat().st_size,
    }


def build_compressed_package(source_dir: Path, output_dir: Path, mode: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in source_dir.iterdir():
        if item.is_file() and item.name != "decoder_model_merged.onnx":
            shutil.copy2(item, output_dir / item.name)

    emb_report = compress_decoder_embedding(
        src_onnx=source_dir / "decoder_model_merged.onnx",
        dst_onnx=output_dir / "decoder_model_merged.onnx",
        mode=mode,
    )
    inspection = inspect_onnx_directory(output_dir)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "embedding_report": emb_report,
        "graph_inspection": inspection,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compress embed_tokens.weight in merged Whisper ONNX decoder.")
    parser.add_argument("--source", type=Path, default=REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel")
    parser.add_argument("--modes", nargs="+", default=["fp16", "int8", "int4"], choices=["fp16", "int8", "int4"])
    parser.add_argument("--tag-prefix", type=str, default="whisper-tiny-en-onnx-int8-perchannel-embed")
    parser.add_argument("--out-report", type=Path, default=REPO_ROOT / "results/phase6/embedding_compression_report.json")
    args = parser.parse_args()

    reports: dict[str, Any] = {}
    for m in args.modes:
        out_dir = REPO_ROOT / "models" / f"{args.tag_prefix}-{m}"
        rep = build_compressed_package(args.source, out_dir, m)
        reports[m] = rep
        er = rep["embedding_report"]
        print(
            f"[embed_{m}] total_dir={rep['graph_inspection']['complete_deployment_mb']:.2f} MB | "
            f"emb={er['original_embedding_bytes']/1e6:.2f}->{er['compressed_embedding_bytes']/1e6:.2f} MB | "
            f"rmse={er['reconstruction_rmse']:.6f} | checker+ort=OK"
        )

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    with args.out_report.open("w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)
    print(f"\nSaved embedding compression report to {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
