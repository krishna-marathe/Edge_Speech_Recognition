"""Diagnose ONNX Runtime CPU performance: KV-cache steps, thread counts (1,2,4), and spinning."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
import torch
from transformers import WhisperProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.benchmark_fp32 import load_manifest, run_performance_mode
from eval.metrics import compute_latency_stats, compute_rtf
from src.asr_engine import load_audio_16k_mono
from src.onnx_asr_engine import ONNXWhisperEngine


def profile_kv_cache_breakdown(model_dir: Path, audio_path: Path, threads: int = 4) -> dict[str, Any]:
    """Profile encoder, step-0 decoder, and cached decoder steps separately."""
    sample = load_audio_16k_mono(audio_path)
    processor = WhisperProcessor.from_pretrained(model_dir, local_files_only=True)
    inputs = processor(sample.waveform, sampling_rate=sample.sample_rate, return_tensors="pt", return_attention_mask=True)
    input_features = inputs["input_features"]
    attention_mask = inputs["attention_mask"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    model = ORTModelForSpeechSeq2Seq.from_pretrained(
        model_dir,
        local_files_only=True,
        provider="CPUExecutionProvider",
        session_options=opts,
        use_io_binding=False,
    )

    # Warm-up 1 run
    _ = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=224, use_cache=True)

    # Time encoder directly
    t0 = time.perf_counter()
    enc_out = model.encoder(input_features=input_features, attention_mask=attention_mask)
    encoder_s = time.perf_counter() - t0

    # Time step-0 decoder (use_cache=True, no past_key_values)
    init_ids = torch.tensor([[50257, 50362]], dtype=torch.long)
    t1 = time.perf_counter()
    dec0 = model.decoder(
        input_ids=init_ids,
        encoder_hidden_states=enc_out.last_hidden_state,
        use_cache=True,
    )
    step0_s = time.perf_counter() - t1

    # Time subsequent cached steps until EOS (50256)
    past = dec0.past_key_values
    next_tok = int(torch.argmax(dec0.logits[:, -1, :], dim=-1).item())
    cached_times: list[float] = []
    tokens = [50257, 50362, next_tok]

    dec_past_module = getattr(model, "decoder_with_past", None) or model.decoder
    while next_tok != 50256 and len(tokens) < 224:
        step_ids = torch.tensor([[next_tok]], dtype=torch.long)
        ts = time.perf_counter()
        dec_n = dec_past_module(
            input_ids=step_ids,
            encoder_hidden_states=enc_out.last_hidden_state,
            past_key_values=past,
            use_cache=True,
        )
        cached_times.append(time.perf_counter() - ts)
        past = dec_n.past_key_values
        next_tok = int(torch.argmax(dec_n.logits[:, -1, :], dim=-1).item())
        tokens.append(next_tok)

    return {
        "model_dir": str(model_dir),
        "threads": threads,
        "has_separate_decoder_with_past": getattr(model, "decoder_with_past", None) is not None,
        "audio_duration_s": sample.duration_s,
        "encoder_time_s": round(encoder_s, 6),
        "decoder_step0_time_s": round(step0_s, 6),
        "cached_step_count": len(cached_times),
        "cached_steps_total_time_s": round(float(sum(cached_times)), 6),
        "cached_step_mean_ms": round(float(np.mean(cached_times)) * 1000.0, 3) if cached_times else 0.0,
        "generated_token_count": len(tokens),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose ORT CPU performance across threads and spinning.")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/manifests/dev-clean-100.csv")
    parser.add_argument("--out-csv", type=Path, default=REPO_ROOT / "results/phase3/thread_count_experiment.csv")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/phase3/ort_performance_diagnosis.json")
    args = parser.parse_args()

    perf_rows = load_manifest(args.manifest, limit=5)
    models_to_test = [
        ("onnx_fp32_unmerged", REPO_ROOT / "models/whisper-tiny-en-onnx-fp32"),
        ("onnx_fp32_compact", REPO_ROOT / "models/whisper-tiny-en-onnx-fp32-compact"),
    ]

    csv_rows: list[dict[str, Any]] = []
    profiles: dict[str, Any] = {}

    for label, mdir in models_to_test:
        profiles[label] = profile_kv_cache_breakdown(mdir, REPO_ROOT / "data/sample.wav", threads=4)
        for threads in [1, 2, 4]:
            for allow_spinning in ["1", "0"]:
                if threads == 1 and allow_spinning == "0":
                    continue
                engine = ONNXWhisperEngine(model_dir=mdir, cpu_threads=threads)
                # Patch session options spinning if disabled
                orig_build = engine._build_session_options

                def _custom_opts(spin=allow_spinning, orig=orig_build):
                    opts = orig()
                    if spin == "0":
                        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    return opts

                engine._build_session_options = _custom_opts  # type: ignore[method-assign]
                load_s = engine.load()

                tmp_csv = REPO_ROOT / f"results/phase3/_tmp_{label}_t{threads}_s{allow_spinning}.csv"
                perf = run_performance_mode(
                    engine=engine,
                    perf_rows=perf_rows,
                    warmup_iterations=3,
                    repetitions=5,
                    perf_csv_path=tmp_csv,
                )
                tmp_csv.unlink(missing_ok=True)

                csv_rows.append(
                    {
                        "model": label,
                        "threads": threads,
                        "allow_spinning": allow_spinning,
                        "load_time_s": round(load_s, 4),
                        "aggregate_inf_rtf": perf["aggregate_inference_rtf"],
                        "aggregate_e2e_rtf": perf["aggregate_end_to_end_rtf"],
                        "inf_median_s": round(perf["inference_latency_stats"]["median_s"], 4),
                        "inf_mean_s": round(perf["inference_latency_stats"]["mean_s"], 4),
                        "inf_p95_s": round(perf["inference_latency_stats"]["p95_s"], 4),
                    }
                )
                print(
                    f"[{label}] threads={threads} spin={allow_spinning} -> "
                    f"inf_RTF={perf['aggregate_inference_rtf']:.4f} inf_median={perf['inference_latency_stats']['median_s']:.4f}s"
                )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump({"kv_cache_profiles": profiles, "thread_experiments": csv_rows}, f, indent=2)

    print(f"\nSaved {args.out_csv} and {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
