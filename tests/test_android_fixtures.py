"""Unit tests for Phase 7A Android fixtures, Mel filterbank, tokenizer, and staged manifest."""

import json
from pathlib import Path
import numpy as np
import pytest


def test_android_fixtures_exist_and_valid():
    meta_path = Path("data/android_fixtures/dyn_int8_embed_int8/fixture_meta.json")
    if not meta_path.is_file():
        pytest.skip("Android fixtures not generated yet.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["input_features_shape"] == [1, 80, 3000]
    assert meta["encoder_hidden_shape"] == [1, 1500, 384]
    assert meta["initial_decoder_ids"] == [50257, 50362]
    assert meta["expected_token_ids"][0] == meta["decoder_step0_top1_token"]
    assert len(meta["expected_token_ids"]) == 10
    assert "artificial intelligence" in meta["expected_transcription"].lower()

    mel_path = Path("data/android_fixtures/dyn_int8_embed_int8/mel_filters_201x80.f32")
    assert mel_path.is_file()
    mel = np.fromfile(mel_path, dtype="<f4")
    assert mel.shape == (201 * 80,)
    assert np.all(np.isfinite(mel))


def test_android_staged_model_manifest_integrity():
    manifest_path = Path("mobile/app/src/main/assets/models/manifest.json")
    if not manifest_path.is_file():
        pytest.skip("Staged Android models not present.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ids = [m["id"] for m in manifest["models"]]
    assert "dyn_int8_embed_int8" in ids
    assert "fp32_compact" in ids
    for m in manifest["models"]:
        if m.get("bundled", True):
            mdir = manifest_path.parent / m["id"]
        else:
            mdir = Path("data/android_staged_models") / m["id"]
        assert (mdir / m["encoder_file"]).is_file()
        assert (mdir / m["decoder_file"]).is_file()
        if m.get("decoder_layout") == "separate":
            assert m.get("decoder_with_past_file")
            assert (mdir / m["decoder_with_past_file"]).is_file()
        assert (mdir / "vocab.json").is_file()
        assert (mdir / "generation_config.json").is_file()
        assert m["required_runtime"] == "com.microsoft.onnxruntime:onnxruntime-android:1.32.0"


def test_whisper_bpe_byte_decoding_parity():
    vocab_path = Path("models/whisper-tiny-en-fp32/vocab.json")
    meta_path = Path("data/android_fixtures/dyn_int8_embed_int8/fixture_meta.json")
    if not vocab_path.is_file() or not meta_path.is_file():
        pytest.skip("Model vocab or fixture not present.")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    id_to_tok = {v: k for k, v in vocab.items()}

    # Build GPT-2/Whisper bytes_to_unicode inverse map (matches WhisperTokenizer.kt)
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    toks = [id_to_tok[i] for i in meta["expected_token_ids"] if i < 50256 and i in id_to_tok]
    raw_bytes = bytearray()
    for ch in "".join(toks):
        if ch in u2b:
            raw_bytes.append(u2b[ch])
        else:
            raw_bytes.extend(ch.encode("utf-8"))
    decoded = raw_bytes.decode("utf-8").strip()
    assert decoded == meta["expected_transcription"]
