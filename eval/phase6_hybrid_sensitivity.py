"""Phase 6B: Encoder vs Decoder sensitivity matrix (FP32, Dynamic INT8, Static INT8 hybrids)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.analyze_generation_errors import detect_repetition
from eval.metrics import build_english_normalizer, compute_corpus_wer, compute_rtf, normalize_text
from src.onnx_asr_engine import ONNXWhisperEngine


def build_screening_manifest(
    dev_100_csv: Path,
    static_pred_csv: Path,
    out_csv: Path,
    count: int = 15,
) -> list[dict[str, str]]:
    """Build deterministic 15-sample screening set including static failure cases and clean clips."""
    with dev_100_csv.open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    by_id = {r["sample_id"]: r for r in all_rows}

    # Include first 5 (performance clips) + top static failure cases + spaced samples
    chosen_ids: list[str] = [r["sample_id"] for r in all_rows[:5]]

    if static_pred_csv.is_file():
        with static_pred_csv.open("r", encoding="utf-8", newline="") as f:
            s_rows = list(csv.DictReader(f))
        s_rows.sort(key=lambda r: int(r["token_count"]), reverse=True)
        for sr in s_rows:
            if sr["sample_id"] not in chosen_ids and sr["sample_id"] in by_id:
                chosen_ids.append(sr["sample_id"])
            if len(chosen_ids) >= 10:
                break

    for r in all_rows[5::10]:
        if r["sample_id"] not in chosen_ids:
            chosen_ids.append(r["sample_id"])
        if len(chosen_ids) >= count:
            break

    selected = [by_id[sid] for sid in chosen_ids[:count]]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(selected)
    return selected


def assemble_hybrid_dir(enc_src_dir: Path, dec_src_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in enc_src_dir.iterdir():
        if item.is_file() and not item.name.endswith(".onnx"):
            shutil.copy2(item, out_dir / item.name)
    shutil.copy2(enc_src_dir / "encoder_model.onnx", out_dir / "encoder_model.onnx")
    shutil.copy2(dec_src_dir / "decoder_model_merged.onnx", out_dir / "decoder_model_merged.onnx")


def evaluate_model_on_manifest(model_dir: Path, rows: list[dict[str, str]], label: str) -> dict[str, Any]:
    engine = ONNXWhisperEngine(model_dir=model_dir, cpu_threads=4, allow_spinning=False)
    load_s = engine.load()
    normalizer = build_english_normalizer(model_dir / "normalizer.json")

    refs, hyps = [], []
    inf_times, durs, tok_counts = [], [], []
    max_tok_hits = 0
    rep_hits = 0

    for row in rows:
        ap = Path(row["audio_path"])
        if not ap.is_absolute():
            ap = REPO_ROOT / ap
        res = engine.transcribe(ap)
        rn = normalize_text(row["reference_text"], normalizer)
        hn = normalize_text(res.raw_text, normalizer)
        refs.append(rn)
        hyps.append(hn)
        inf_times.append(res.inference_latency_s)
        durs.append(res.audio_duration_s)
        tok_counts.append(res.token_count)
        if res.token_count >= 224:
            max_tok_hits += 1
        if detect_repetition(hn):
            rep_hits += 1

    wer = compute_corpus_wer(refs, hyps, already_normalized=True)
    total_bytes = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())
    return {
        "label": label,
        "model_dir": str(model_dir),
        "total_size_mb": round(total_bytes / 1e6, 2),
        "wer_percent": round(wer.wer * 100.0, 4),
        "substitutions": wer.substitutions,
        "deletions": wer.deletions,
        "insertions": wer.insertions,
        "mean_tokens": round(sum(tok_counts) / len(tok_counts), 2),
        "max_token_hits": max_tok_hits,
        "repetition_hits": rep_hits,
        "inf_rtf": round(compute_rtf(sum(inf_times), sum(durs)), 4),
        "load_time_s": round(load_s, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6B encoder-decoder hybrid sensitivity matrix.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/phase6")
    args = parser.parse_args()

    screen_csv = REPO_ROOT / "data/manifests/dev-clean-15-screen.csv"
    rows = build_screening_manifest(
        dev_100_csv=REPO_ROOT / "data/manifests/dev-clean-100.csv",
        static_pred_csv=REPO_ROOT / "results/phase4/minmax_100/cpu_20261204T214143Z/predictions.csv",
        out_csv=screen_csv,
        count=15,
    )

    fp32_dir = REPO_ROOT / "models/whisper-tiny-en-onnx-fp32-compact"
    dyn_dir = REPO_ROOT / "models/whisper-tiny-en-onnx-int8-perchannel"
    stat_dir = REPO_ROOT / "models/whisper-tiny-en-onnx-static-minmax_100"

    combos = [
        ("FP32_Enc + FP32_Dec", fp32_dir, fp32_dir),
        ("DynINT8_Enc + FP32_Dec", dyn_dir, fp32_dir),
        ("FP32_Enc + DynINT8_Dec", fp32_dir, dyn_dir),
        ("StatINT8_Enc + FP32_Dec", stat_dir, fp32_dir),
        ("FP32_Enc + StatINT8_Dec", fp32_dir, stat_dir),
        ("StatINT8_Enc + DynINT8_Dec", stat_dir, dyn_dir),
        ("DynINT8_Enc + StatINT8_Dec", dyn_dir, stat_dir),
    ]

    hybrids_root = REPO_ROOT / "models/phase6_hybrids"
    results: list[dict[str, Any]] = []

    for label, enc_d, dec_d in combos:
        tag = label.lower().replace(" + ", "_").replace(" ", "_")
        hdir = hybrids_root / tag
        assemble_hybrid_dir(enc_d, dec_d, hdir)
        res = evaluate_model_on_manifest(hdir, rows, label)
        results.append(res)
        print(
            f"[{label}] size={res['total_size_mb']}MB | WER={res['wer_percent']:.2f}% "
            f"(S={res['substitutions']}, D={res['deletions']}, I={res['insertions']}) | "
            f"mean_toks={res['mean_tokens']} | reps={res['repetition_hits']} | RTF={res['inf_rtf']}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / "encoder_decoder_sensitivity.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    json_out = args.out_dir / "encoder_decoder_sensitivity.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "screening_manifest": str(screen_csv),
                "screening_sample_ids": [r["sample_id"] for r in rows],
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved {csv_out} and {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
