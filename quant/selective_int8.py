"""Phase 6C/6D: Fine-grained layer sensitivity screening and selective-precision INT8 models."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import onnx
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.phase6_hybrid_sensitivity import assemble_hybrid_dir, evaluate_model_on_manifest
from export.analyze_weights import _iter_subgraphs
from quant.analyze_sensitivity import classify_whisper_node, compare_encoder_and_decoder_logits
from quant.calibration_reader import WhisperStreamingCalibrationReader
from quant.static_int8 import ensure_preprocessed_graphs, inspect_qdq_coverage


def get_encoder_nodes_by_filter(
    onnx_path: Path,
    exclude_groups: set[str] | None = None,
    exclude_layers: set[str] | None = None,
) -> list[str]:
    """Return MatMul/Gemm node names to exclude from static quantization."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    exclude_groups = exclude_groups or set()
    exclude_layers = exclude_layers or set()
    excluded: list[str] = []

    for _, sg in _iter_subgraphs(model.graph):
        init_names = {init.name for init in sg.initializer}
        for node in sg.node:
            if node.op_type not in ("MatMul", "Gemm") or not node.name:
                continue
            info = classify_whisper_node(node, init_names, "encoder")
            if info["group"] in exclude_groups or info["layer"] in exclude_layers:
                excluded.append(node.name)
    return excluded


def build_selective_static_encoder(
    preproc_enc: Path,
    out_enc: Path,
    cal_rows: list[dict[str, str]],
    source_onnx_dir: Path,
    nodes_to_exclude: list[str],
) -> dict[str, Any]:
    reader = WhisperStreamingCalibrationReader(
        manifest_rows=cal_rows,
        source_onnx_dir=source_onnx_dir,
        graph_kind="encoder",
        cpu_threads=4,
    )
    quantize_static(
        model_input=str(preproc_enc),
        model_output=str(out_enc),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=nodes_to_exclude,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={"WeightSymmetric": True, "ActivationSymmetric": False},
    )
    return inspect_qdq_coverage(out_enc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6C encoder layer sensitivity screening.")
    parser.add_argument("--cal-samples", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/phase6")
    args = parser.parse_args()

    with (REPO_ROOT / "configs/static_quantization.yaml").open("r", encoding="utf-8") as f:
        scfg = yaml.safe_load(f)["static_quantization"]

    source_onnx_dir = REPO_ROOT / scfg["source_onnx_dir"]
    cache_dir = REPO_ROOT / scfg["calibration_cache_dir"]
    preproc_dir = ensure_preprocessed_graphs(source_onnx_dir, cache_dir / "preprocessed_fp32", scfg)
    preproc_enc = preproc_dir / "encoder_model.onnx"

    with (REPO_ROOT / f"data/manifests/calibration-{args.cal_samples}.csv").open("r", encoding="utf-8", newline="") as f:
        cal_rows = list(csv.DictReader(f))
    with (REPO_ROOT / "data/manifests/dev-clean-15-screen.csv").open("r", encoding="utf-8", newline="") as f:
        screen_rows = list(csv.DictReader(f))

    fp32_compact_dir = REPO_ROOT / "models/whisper-tiny-en-onnx-fp32-compact"
    stat_dec_dir = REPO_ROOT / "models/whisper-tiny-en-onnx-static-minmax_100"

    experiments = [
        ("enc_const_only (excl act_matmul)", {"self_attn_act_matmul", "other_act_matmul"}, set()),
        ("enc_no_self_attn_proj", {"self_attn_proj"}, set()),
        ("enc_no_ffn", {"ffn"}, set()),
        ("enc_no_layer0", set(), {"layer_0"}),
        ("enc_no_layer3", set(), {"layer_3"}),
        ("enc_no_layer0_3_and_act_matmul", {"self_attn_act_matmul", "other_act_matmul"}, {"layer_0", "layer_3"}),
    ]

    sens_root = REPO_ROOT / "models/phase6_sensitivity"
    results: list[dict[str, Any]] = []

    for tag_label, ex_groups, ex_layers in experiments:
        tag = tag_label.split(" ")[0]
        mdir = sens_root / tag
        assemble_hybrid_dir(fp32_compact_dir, stat_dec_dir, mdir)

        excluded_nodes = get_encoder_nodes_by_filter(preproc_enc, exclude_groups=ex_groups, exclude_layers=ex_layers)
        cov = build_selective_static_encoder(
            preproc_enc=preproc_enc,
            out_enc=mdir / "encoder_model.onnx",
            cal_rows=cal_rows,
            source_onnx_dir=source_onnx_dir,
            nodes_to_exclude=excluded_nodes,
        )
        logit_res = compare_encoder_and_decoder_logits(fp32_compact_dir, mdir, REPO_ROOT / "data/sample.wav")
        eval_res = evaluate_model_on_manifest(mdir, screen_rows, tag_label)

        row = {
            "experiment": tag_label,
            "excluded_node_count": len(excluded_nodes),
            "enc_int8_coverage_pct": cov["int8_weight_byte_coverage_pct"],
            "enc_rel_l2_error": round(logit_res["encoder_diff"]["rel_l2_error"], 4),
            "dec_logits_rel_l2": round(logit_res["decoder_step0_logits_diff"]["rel_l2_error"], 4),
            "wer_percent": eval_res["wer_percent"],
            "substitutions": eval_res["substitutions"],
            "deletions": eval_res["deletions"],
            "insertions": eval_res["insertions"],
            "mean_tokens": eval_res["mean_tokens"],
            "repetition_hits": eval_res["repetition_hits"],
            "inf_rtf": eval_res["inf_rtf"],
            "total_size_mb": eval_res["total_size_mb"],
        }
        results.append(row)
        print(
            f"[{tag_label}] excl={len(excluded_nodes)} | cov={cov['int8_weight_byte_coverage_pct']}% | "
            f"enc_l2={row['enc_rel_l2_error']} | WER={row['wer_percent']:.2f}% | reps={row['repetition_hits']}"
        )

    results.sort(key=lambda r: r["wer_percent"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "layer_sensitivity_ranking.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    json_path = args.out_dir / "layer_sensitivity_ranking.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "results": results}, f, indent=2)

    print(f"\nSaved {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
