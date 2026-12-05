"""Unit tests for Phase 4 calibration manifests, streaming readers, and split separation."""

import csv
from pathlib import Path
import numpy as np
import pytest

from quant.calibration_reader import NPZCalibrationDataReader
from scripts.prepare_calibration import build_nested_subsets
from scripts.prepare_librispeech import assert_disjoint_splits


def test_nested_calibration_subsets_deterministic():
    rows = [{"sample_id": f"id-{i}", "speaker_id": f"spk-{i % 5}"} for i in range(500)]
    subs = build_nested_subsets(rows, sizes=(50, 100, 200, 500))
    assert len(subs[50]) == 50
    assert len(subs[100]) == 100
    assert len(subs[200]) == 200
    assert len(subs[500]) == 500
    assert subs[50] == subs[100][:50]
    assert subs[100] == subs[200][:100]
    assert subs[200] == subs[500][:200]


def test_calibration_manifests_disjoint_from_dev_clean():
    dev_path = Path("data/manifests/dev-clean.csv")
    cal_path = Path("data/manifests/calibration-500.csv")
    if not dev_path.is_file() or not cal_path.is_file():
        pytest.skip("Manifests not present.")

    with dev_path.open("r", encoding="utf-8", newline="") as f:
        dev_rows = list(csv.DictReader(f))
    with cal_path.open("r", encoding="utf-8", newline="") as f:
        cal_rows = list(csv.DictReader(f))

    assert len(cal_rows) == 500
    assert_disjoint_splits([("dev-clean", dev_rows), ("calibration-500", cal_rows)])


def test_npz_calibration_reader_streaming_and_reset(tmp_path: Path):
    p1 = tmp_path / "rec1.npz"
    p2 = tmp_path / "rec2.npz"
    np.savez(p1, input_ids=np.array([[50257, 50362]], dtype=np.int64), encoder_hidden_states=np.ones((1, 4, 8), dtype=np.float32))
    np.savez(p2, input_ids=np.array([[50257, 50362]], dtype=np.int64), encoder_hidden_states=np.zeros((1, 4, 8), dtype=np.float32))

    reader = NPZCalibrationDataReader([p1, p2], expected_input_names=["input_ids", "encoder_hidden_states"])
    assert len(reader) == 2

    item1 = reader.get_next()
    assert item1 is not None
    assert item1["input_ids"].dtype == np.int64
    assert item1["encoder_hidden_states"].dtype == np.float32
    assert item1["encoder_hidden_states"].shape == (1, 4, 8)

    item2 = reader.get_next()
    assert item2 is not None
    assert reader.get_next() is None

    reader.rewind()
    item1_again = reader.get_next()
    assert item1_again is not None
    assert np.allclose(item1_again["encoder_hidden_states"], 1.0)
