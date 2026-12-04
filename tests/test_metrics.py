"""Unit tests for eval/metrics.py (offline, no GPU or model files required)."""

from pathlib import Path
import pytest

from eval.metrics import (
    compute_artifact_sizes,
    compute_compression_ratio,
    compute_corpus_wer,
    compute_latency_stats,
    compute_rtf,
    compute_speedup,
    normalize_text,
)


def test_text_normalization_consistency():
    assert normalize_text("Hello, World! Twenty-one") == "hello world 21"
    assert normalize_text("  IT'S   a   test. ") == "it is a test"


def test_wer_exact_match_and_edits():
    res_exact = compute_corpus_wer(["hello world"], ["Hello, world!"])
    assert res_exact.wer == 0.0
    assert res_exact.substitutions == 0
    assert res_exact.deletions == 0
    assert res_exact.insertions == 0

    # 1 substitution out of 4 words -> WER = 0.25
    res_sub = compute_corpus_wer(["the cat sat down"], ["the dog sat down"])
    assert res_sub.substitutions == 1
    assert res_sub.deletions == 0
    assert res_sub.insertions == 0
    assert res_sub.wer == pytest.approx(0.25)


def test_corpus_wer_aggregates_words_not_utterance_averages():
    # Utterance 1: 1 word, 1 error (utt WER = 1.0)
    # Utterance 2: 9 words, 0 errors (utt WER = 0.0)
    # Mean of utterance WERs would be 0.50, but corpus WER is 1 / 10 = 0.10.
    refs = ["hello", "alpha beta gamma delta epsilon zeta eta theta iota"]
    hyps = ["world", "alpha beta gamma delta epsilon zeta eta theta iota"]
    res = compute_corpus_wer(refs, hyps)
    assert res.ref_words == 10
    assert res.substitutions == 1
    assert res.wer == pytest.approx(0.10)


def test_wer_empty_inputs_handled_explicitly():
    with pytest.raises(ValueError, match="empty"):
        compute_corpus_wer([], [])

    with pytest.raises(ValueError, match="empty"):
        compute_corpus_wer(["   "], ["hello"])

    # Empty prediction against non-empty reference -> all deletions, WER = 1.0
    res = compute_corpus_wer(["alpha beta gamma"], [""])
    assert res.deletions == 3
    assert res.wer == pytest.approx(1.0)


def test_rtf_and_latency_stats():
    assert compute_rtf(0.5, 2.0) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        compute_rtf(0.5, 0.0)

    stats = compute_latency_stats([0.1, 0.2, 0.3, 0.4, 0.5])
    assert stats.count == 5
    assert stats.mean_s == pytest.approx(0.3)
    assert stats.median_s == pytest.approx(0.3)
    assert stats.min_s == pytest.approx(0.1)
    assert stats.max_s == pytest.approx(0.5)


def test_compression_ratio_speedup_and_artifact_sizes(tmp_path: Path):
    assert compute_compression_ratio(150.0, 50.0) == pytest.approx(3.0)
    assert compute_speedup(2.0, 0.5) == pytest.approx(4.0)

    (tmp_path / "model.onnx").write_bytes(b"a" * 1000)
    (tmp_path / "tokenizer.json").write_bytes(b"b" * 250)
    sizes = compute_artifact_sizes(tmp_path)
    assert sizes["file_count"] == 2
    assert sizes["weight_file_bytes"] == 1000
    assert sizes["total_artifact_bytes"] == 1250
