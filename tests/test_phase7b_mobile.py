"""Unit tests for Phase 7B mobile staging, dataset, parity fixtures, and Android app structure."""

import json
import wave
from pathlib import Path

import numpy as np
import pytest


def test_phase7b_nine_model_manifest():
    manifest_path = Path("mobile/app/src/main/assets/models/manifest.json")
    if not manifest_path.is_file():
        pytest.skip("Android models manifest not staged.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest["models"]
    assert len(models) == 9
    bundled = [m["id"] for m in models if m.get("bundled")]
    external = [m["id"] for m in models if not m.get("bundled")]
    assert set(bundled) == {"dyn_int8_embed_int8", "fp32_compact"}
    assert len(external) == 7
    assert any(m["decoder_layout"] == "separate" and m["id"] == "fp16_storage" for m in models)


def test_phase7b_dev_clean_15_dataset():
    ds_dir = Path("mobile/app/src/main/assets/datasets/dev_clean_15")
    manifest_path = ds_dir / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("dev_clean_15 dataset not staged.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dataset_id"] == "dev_clean_15"
    assert manifest["sample_count"] == 15
    assert len(manifest["samples"]) == 15
    for sample in manifest["samples"]:
        wav_path = ds_dir / sample["audio_file"]
        assert wav_path.is_file()
        assert sample["reference_text"].strip() != ""
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000
            assert wf.getsampwidth() == 2


def test_phase7b_parity_fixtures():
    p_dir = Path("mobile/app/src/main/assets/fixtures/sample_parity")
    meta_path = p_dir / "fixture_meta.json"
    if not meta_path.is_file():
        pytest.skip("Parity fixtures not staged.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["initial_decoder_ids"] == [50257, 50362]
    assert len(meta["expected_token_ids"]) == 10
    feats = np.fromfile(p_dir / "input_features.f32", dtype="<f4")
    enc = np.fromfile(p_dir / "encoder_hidden_states.f32", dtype="<f4")
    logits = np.fromfile(p_dir / "decoder_step0_logits.f32", dtype="<f4")
    assert feats.shape == (1 * 80 * 3000,)
    assert enc.shape == (1 * 1500 * 384,)
    assert logits.shape == (1 * 2 * 51864,)
    assert np.all(np.isfinite(feats))
    assert np.all(np.isfinite(enc))
    assert np.all(np.isfinite(logits))


def test_phase7b_android_sources_and_offline_manifest():
    manifest_xml = Path("mobile/app/src/main/AndroidManifest.xml").read_text(encoding="utf-8")
    assert "android.permission.RECORD_AUDIO" in manifest_xml
    assert "android.permission.INTERNET" not in manifest_xml

    java_dir = Path("mobile/app/src/main/java/com/edgeasr/app")
    expected_classes = [
        "MainActivity.kt",
        "WhisperOnnxEngine.kt",
        "WhisperPreprocessor.kt",
        "WavReader.kt",
        "WhisperTokenizer.kt",
        "AudioRecorder.kt",
        "MemoryProfiler.kt",
        "EnergyProfiler.kt",
        "WerEvaluator.kt",
        "ResultExporter.kt",
        "MobileBenchmarkRunner.kt",
    ]
    for cls in expected_classes:
        assert (java_dir / cls).is_file(), f"Missing {cls}"


def test_phase7a_provenance_record():
    prov_path = Path("results/mobile/smoke_tests/phase7a_sm_a156e_preliminary.json")
    assert prov_path.is_file()
    data = json.loads(prov_path.read_text(encoding="utf-8"))
    assert data["device"]["model"] == "SM-A156E"
    assert "not formal repeated benchmark results" in data["provenance"].lower()
    assert len(data["preliminary_runs"]) >= 2
