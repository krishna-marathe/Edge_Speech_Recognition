"""Phase 6A: Analyze generation errors, token counts, repetition loops, and per-utterance WER."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import jiwer
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def detect_repetition(text: str, ngram_size: int = 3, min_repeats: int = 3) -> bool:
    """Detect repeated n-gram phrases indicative of autoregressive decoder loops."""
    words = text.strip().split()
    if len(words) < ngram_size * min_repeats:
        return False
    ngrams = [tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)]
    counts = Counter(ngrams)
    return any(c >= min_repeats for c in counts.values())


def analyze_predictions_csv(pred_csv: Path, max_tokens_threshold: int = 224) -> dict[str, Any]:
    with pred_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty predictions CSV: {pred_csv}")

    utt_wers: list[float] = []
    token_counts: list[int] = []
    max_token_hits = 0
    empty_preds = 0
    repetition_hits = 0
    total_s = total_d = total_i = total_ref_words = 0
    per_utt_records: list[dict[str, Any]] = []

    for row in rows:
        ref = row["reference_normalized"]
        hyp = row["prediction_normalized"]
        tok_cnt = int(row["token_count"])
        token_counts.append(tok_cnt)

        # Whisper tiny.en starts with 2 prompt tokens (<|startoftranscript|>, <|notimestamps|>)
        if tok_cnt >= max_tokens_threshold:
            max_token_hits += 1
        if not hyp.strip():
            empty_preds += 1
        rep = detect_repetition(hyp)
        if rep:
            repetition_hits += 1

        out = jiwer.process_words(ref, hyp)
        rw = int(out.hits + out.substitutions + out.deletions)
        uw = float(out.substitutions + out.deletions + out.insertions) / float(rw) if rw > 0 else 0.0
        utt_wers.append(uw * 100.0)
        total_s += int(out.substitutions)
        total_d += int(out.deletions)
        total_i += int(out.insertions)
        total_ref_words += rw

        per_utt_records.append(
            {
                "sample_id": row["sample_id"],
                "utt_wer_pct": round(uw * 100.0, 2),
                "token_count": tok_cnt,
                "repetition": rep,
                "S": int(out.substitutions),
                "D": int(out.deletions),
                "I": int(out.insertions),
                "ref_norm": ref,
                "hyp_norm": hyp,
            }
        )

    per_utt_records.sort(key=lambda r: r["utt_wer_pct"], reverse=True)
    corpus_wer = ((total_s + total_d + total_i) / total_ref_words) * 100.0 if total_ref_words else 0.0

    return {
        "utterance_count": len(rows),
        "corpus_wer_pct": round(corpus_wer, 4),
        "substitutions": total_s,
        "deletions": total_d,
        "insertions": total_i,
        "token_count_stats": {
            "mean": round(float(np.mean(token_counts)), 2),
            "median": float(np.median(token_counts)),
            "max": int(max(token_counts)),
        },
        "max_token_limit_hits": max_token_hits,
        "max_token_limit_pct": round((max_token_hits / len(rows)) * 100.0, 2),
        "empty_transcriptions": empty_preds,
        "repetition_failure_count": repetition_hits,
        "repetition_failure_pct": round((repetition_hits / len(rows)) * 100.0, 2),
        "per_utt_wer_distribution": {
            "median_pct": round(float(np.median(utt_wers)), 2),
            "p90_pct": round(float(np.percentile(utt_wers, 90)), 2),
            "max_pct": round(float(np.max(utt_wers)), 2),
            "gt_50_pct_count": sum(1 for w in utt_wers if w > 50.0),
        },
        "worst_5_cases": per_utt_records[:5],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Phase 3/4 generation errors.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/phase6/static_failure_analysis.json")
    args = parser.parse_args()

    candidates = {
        "onnx_fp32_compact": REPO_ROOT / "results/phase3/onnx_fp32_compact/cpu_20261204T183755Z/predictions.csv",
        "dyn_int8_perchannel": REPO_ROOT / "results/phase3/onnx_int8_perchannel/cpu_20261204T185222Z/predictions.csv",
        "static_minmax_50": REPO_ROOT / "results/phase4/minmax_50/cpu_20261204T213905Z/predictions.csv",
        "static_minmax_100": REPO_ROOT / "results/phase4/minmax_100/cpu_20261204T214143Z/predictions.csv",
        "static_minmax_200": REPO_ROOT / "results/phase4/minmax_200/cpu_20261204T230816Z/predictions.csv",
        "static_minmax_100_conv": REPO_ROOT / "results/phase4/minmax_100_conv/cpu_20261204T231029Z/predictions.csv",
    }

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models": {},
    }
    for name, csv_path in candidates.items():
        if csv_path.is_file():
            res = analyze_predictions_csv(csv_path)
            report["models"][name] = res
            print(
                f"[{name}] WER={res['corpus_wer_pct']:.2f}% | "
                f"mean_toks={res['token_count_stats']['mean']} | "
                f"max_tok_hits={res['max_token_limit_hits']} ({res['max_token_limit_pct']}%) | "
                f"repeats={res['repetition_failure_count']} ({res['repetition_failure_pct']}%) | "
                f"empty={res['empty_transcriptions']}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved failure analysis to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
