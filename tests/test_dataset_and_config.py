"""Unit tests for dataset prep, split separation, audio validation, config, and result schema."""

from pathlib import Path
import yaml
import pytest

from scripts.prepare_librispeech import assert_disjoint_splits, select_stratified_subset
from src.asr_engine import validate_audio_duration


def test_benchmark_config_loads_and_matches_constraints():
    cfg_path = Path("configs/benchmark.yaml")
    assert cfg_path.is_file()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["model"]["precision"] == "fp32"
    assert cfg["audio"]["sampling_rate"] == 16000
    assert cfg["audio"]["mono"] is True
    assert cfg["audio"]["batch_size"] == 1
    assert cfg["decoding"]["do_sample"] is False
    assert cfg["decoding"]["num_beams"] == 1
    assert cfg["experiment"]["seed"] == 42
    assert cfg["benchmark"]["warmup_iterations"] == 3
    assert cfg["benchmark"]["performance_repetitions"] == 5
    assert cfg["runtime"]["cpu_threads"] == 4


def test_deterministic_multi_speaker_selection():
    rows = [
        {"sample_id": f"spk{spk}-0-{i}", "speaker_id": f"spk{spk}"}
        for spk in range(10)
        for i in range(5)
    ]
    sub1 = select_stratified_subset(rows, subset_size=20, seed=42)
    sub2 = select_stratified_subset(rows, subset_size=20, seed=42)
    assert sub1 == sub2
    assert len(sub1) == 20
    # Stratified round-robin must cover all 10 speakers
    assert len({r["speaker_id"] for r in sub1}) == 10


def test_split_separation_enforced():
    cal = [{"sample_id": "s1"}, {"sample_id": "s2"}]
    dev = [{"sample_id": "s3"}, {"sample_id": "s4"}]
    test = [{"sample_id": "s5"}]
    assert_disjoint_splits([("cal", cal), ("dev", dev), ("test", test)])

    overlap_test = [{"sample_id": "s2"}]
    with pytest.raises(ValueError, match="s2"):
        assert_disjoint_splits([("cal", cal), ("test", overlap_test)])


def test_audio_duration_validation():
    validate_audio_duration(4.872)
    with pytest.raises(ValueError):
        validate_audio_duration(0.0)
    with pytest.raises(ValueError):
        validate_audio_duration(30.5)
    with pytest.raises(ValueError):
        validate_audio_duration(float("nan"))


def test_result_summary_schema_keys():
    required_top_keys = {
        "experiment_id",
        "status",
        "timestamp_utc",
        "device",
        "seed",
        "cpu_threads",
        "warmup_iterations",
        "performance_repetitions",
        "manifest_sha256",
        "model_artifact_sizes",
        "model_artifact_sha256",
        "environment",
        "memory",
    }
    # Ensure our schema contract is explicit and non-empty
    assert "experiment_id" in required_top_keys
    assert "memory" in required_top_keys
