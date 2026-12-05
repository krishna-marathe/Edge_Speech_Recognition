"""Phase 6A/6C: Map ONNX nodes to Whisper blocks/ops and compare numerical sensitivity."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from transformers import WhisperProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export.analyze_weights import _iter_subgraphs
from export.validate_onnx import compute_array_diff_stats
from src.asr_engine import load_audio_16k_mono


def classify_whisper_node(node: onnx.NodeProto, init_names: set[str], role_hint: str) -> dict[str, str]:
    """Map an ONNX node to Whisper block, component group, and constant-vs-activation MatMul."""
    name = node.name or ""
    op = node.op_type

    layer_match = re.search(r"layers\.(\d+)", name)
    layer_id = f"layer_{layer_match.group(1)}" if layer_match else "non_layer"

    if op in ("LayerNormalization", "SimplifiedLayerNormalization"):
        group = "normalization"
    elif op == "Softmax":
        group = "softmax"
    elif op == "Conv":
        group = "conv_frontend"
    elif op == "Gather" and "embed_tokens" in name:
        group = "token_embedding"
    elif op == "MatMul":
        has_const_weight = any(inp in init_names for inp in node.input)
        if "self_attn" in name:
            if any(p in name for p in ("q_proj", "k_proj", "v_proj", "out_proj")):
                group = "self_attn_proj"
            else:
                group = "self_attn_act_matmul" if not has_const_weight else "self_attn_proj"
        elif "encoder_attn" in name:
            if any(p in name for p in ("q_proj", "k_proj", "v_proj", "out_proj")):
                group = "cross_attn_proj"
            else:
                group = "cross_attn_act_matmul" if not has_const_weight else "cross_attn_proj"
        elif "fc1" in name or "fc2" in name:
            group = "ffn"
        elif "proj_out" in name or (has_const_weight and layer_id == "non_layer"):
            group = "lm_head"
        else:
            group = "other_const_matmul" if has_const_weight else "other_act_matmul"
    else:
        group = "other"

    return {
        "component": role_hint,
        "layer": layer_id,
        "group": group,
        "op_type": op,
        "node_name": name,
        "is_const_weight_matmul": str(op == "MatMul" and any(inp in init_names for inp in node.input)),
    }


def map_onnx_graph_nodes(onnx_path: Path, role_hint: str) -> dict[str, Any]:
    """Return node-group mapping and counts for an ONNX graph."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    group_nodes: dict[str, list[str]] = defaultdict(list)
    layer_group_counts: dict[str, int] = defaultdict(int)

    for _, sg in _iter_subgraphs(model.graph):
        init_names = {init.name for init in sg.initializer}
        for node in sg.node:
            info = classify_whisper_node(node, init_names, role_hint)
            if info["group"] != "other" and node.name:
                group_nodes[info["group"]].append(node.name)
                layer_group_counts[f"{info['layer']}:{info['group']}"] += 1

    return {
        "file_name": onnx_path.name,
        "group_counts": {k: len(v) for k, v in sorted(group_nodes.items())},
        "layer_group_counts": dict(sorted(layer_group_counts.items())),
        "group_node_names": {k: v for k, v in sorted(group_nodes.items())},
    }


def compare_encoder_and_decoder_logits(
    ref_dir: Path,
    cand_dir: Path,
    audio_path: Path,
) -> dict[str, Any]:
    """Compare encoder hidden states and initial decoder logits vs FP32 reference."""
    sample = load_audio_16k_mono(audio_path)
    processor = WhisperProcessor.from_pretrained(ref_dir, local_files_only=True)
    input_features = processor(sample.waveform, sampling_rate=sample.sample_rate, return_tensors="np")["input_features"]
    init_ids = np.array([[50257, 50362]], dtype=np.int64)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

    ref_enc = ort.InferenceSession(str(ref_dir / "encoder_model.onnx"), opts, providers=["CPUExecutionProvider"])
    cand_enc = ort.InferenceSession(str(cand_dir / "encoder_model.onnx"), opts, providers=["CPUExecutionProvider"])

    ref_enc_out = ref_enc.run(None, {"input_features": input_features})[0]
    cand_enc_out = cand_enc.run(None, {"input_features": input_features})[0]
    enc_diff = compute_array_diff_stats(ref_enc_out, cand_enc_out)

    # Decoder (handle merged vs separate)
    def _run_dec0(mdir: Path, enc_h: np.ndarray) -> np.ndarray:
        merged = mdir / "decoder_model_merged.onnx"
        if merged.is_file():
            sess = ort.InferenceSession(str(merged), opts, providers=["CPUExecutionProvider"])
            feed = {"input_ids": init_ids, "encoder_hidden_states": enc_h, "use_cache_branch": np.array([False], dtype=bool)}
            # Provide dummy past_key_values if merged requires them
            for inp in sess.get_inputs():
                if inp.name not in feed:
                    shape = [1 if isinstance(d, str) else d for d in inp.shape]
                    # past_decoder_sequence_length -> 0
                    shape = [0 if (isinstance(d, str) and "past_decoder" in d) else (1 if isinstance(d, str) else d) for d in inp.shape]
                    feed[inp.name] = np.zeros(shape, dtype=np.float32)
            return sess.run(None, feed)[0]
        sess = ort.InferenceSession(str(mdir / "decoder_model.onnx"), opts, providers=["CPUExecutionProvider"])
        return sess.run(None, {"input_ids": init_ids, "encoder_hidden_states": enc_h})[0]

    ref_logits = _run_dec0(ref_dir, ref_enc_out)
    cand_logits = _run_dec0(cand_dir, cand_enc_out)
    dec_diff = compute_array_diff_stats(ref_logits, cand_logits)

    ref_top1 = int(np.argmax(ref_logits[0, -1, :]))
    cand_top1 = int(np.argmax(cand_logits[0, -1, :]))

    return {
        "candidate_dir": str(cand_dir),
        "encoder_diff": enc_diff,
        "decoder_step0_logits_diff": dec_diff,
        "ref_top1_token": ref_top1,
        "cand_top1_token": cand_top1,
        "top1_match": ref_top1 == cand_top1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Map Whisper ONNX nodes and compare logit sensitivity.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/phase6/node_mapping_and_logits.json")
    args = parser.parse_args()

    unmerged_dir = REPO_ROOT / "models/whisper-tiny-en-onnx-fp32"
    compact_dir = REPO_ROOT / "models/whisper-tiny-en-onnx-fp32-compact"
    audio_path = REPO_ROOT / "data/sample.wav"

    enc_map = map_onnx_graph_nodes(unmerged_dir / "encoder_model.onnx", "encoder")
    dec_map = map_onnx_graph_nodes(unmerged_dir / "decoder_model.onnx", "decoder")

    logit_checks = []
    for name, cdir in [
        ("dyn_int8_perchannel", REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel"),
        ("static_minmax_100", REPO_ROOT / "models/whisper-tiny-en-onnx-static-minmax_100"),
        ("static_minmax_200", REPO_ROOT / "models/whisper-tiny-en-onnx-static-minmax_200"),
    ]:
        if cdir.is_dir():
            res = compare_encoder_and_decoder_logits(compact_dir, cdir, audio_path)
            res["name"] = name
            logit_checks.append(res)
            print(
                f"[{name}] enc_rel_l2={res['encoder_diff']['rel_l2_error']:.4f} | "
                f"dec_rel_l2={res['decoder_step0_logits_diff']['rel_l2_error']:.4f} | "
                f"top1_match={res['top1_match']}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "encoder_node_mapping": enc_map["group_counts"],
                "decoder_node_mapping": dec_map["group_counts"],
                "encoder_layer_groups": enc_map["layer_group_counts"],
                "decoder_layer_groups": dec_map["layer_group_counts"],
                "logit_comparisons": logit_checks,
            },
            f,
            indent=2,
        )
    print(f"Saved node mapping and logit checks to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
