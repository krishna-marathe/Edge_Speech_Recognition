"""Streaming ONNX Runtime CalibrationDataReader implementations (disk-backed NPZ and zero-disk streaming)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader
from transformers import WhisperProcessor

from src.asr_engine import load_audio_16k_mono

REPO_ROOT = Path(__file__).resolve().parents[1]


class NPZCalibrationDataReader(CalibrationDataReader):
    """Streaming CalibrationDataReader that reads one .npz calibration record at a time."""

    def __init__(
        self,
        record_paths: Sequence[str | Path],
        expected_input_names: Sequence[str] | None = None,
    ) -> None:
        self.record_paths = [Path(p) for p in record_paths]
        if not self.record_paths:
            raise ValueError("record_paths cannot be empty.")
        self.expected_input_names = list(expected_input_names) if expected_input_names is not None else None
        self._index = 0

    def __len__(self) -> int:
        return len(self.record_paths)

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self.record_paths):
            return None
        path = self.record_paths[self._index]
        self._index += 1

        with np.load(path, allow_pickle=False) as data:
            if self.expected_input_names is not None:
                missing = [name for name in self.expected_input_names if name not in data.files]
                if missing:
                    raise KeyError(f"Record {path} missing expected inputs: {missing}")
                return {name: np.array(data[name], copy=True) for name in self.expected_input_names}
            return {name: np.array(data[name], copy=True) for name in data.files}

    def rewind(self) -> None:
        self._index = 0

    def reset(self) -> None:
        self.rewind()


class WhisperStreamingCalibrationReader(CalibrationDataReader):
    """Zero-disk streaming CalibrationDataReader for Whisper encoder, decoder, and decoder_with_past."""

    def __init__(
        self,
        manifest_rows: Sequence[dict[str, str]],
        source_onnx_dir: str | Path,
        graph_kind: str,
        max_cached_steps_per_utterance: int = 4,
        max_new_tokens: int = 224,
        cpu_threads: int = 4,
    ) -> None:
        if not manifest_rows:
            raise ValueError("manifest_rows cannot be empty.")
        if graph_kind not in {"encoder", "decoder", "decoder_with_past"}:
            raise ValueError(f"Unsupported graph_kind: {graph_kind}")

        self.manifest_rows = list(manifest_rows)
        self.source_onnx_dir = Path(source_onnx_dir)
        self.graph_kind = graph_kind
        self.max_cached_steps = int(max_cached_steps_per_utterance)
        self.max_new_tokens = int(max_new_tokens)

        self.processor = WhisperProcessor.from_pretrained(self.source_onnx_dir, local_files_only=True)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(cpu_threads)
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self.enc_sess = None
        self.dec_sess = None
        self.past_sess = None
        if graph_kind in {"decoder", "decoder_with_past"}:
            self.enc_sess = ort.InferenceSession(
                str(self.source_onnx_dir / "encoder_model.onnx"), opts, providers=["CPUExecutionProvider"]
            )
        if graph_kind == "decoder_with_past":
            self.dec_sess = ort.InferenceSession(
                str(self.source_onnx_dir / "decoder_model.onnx"), opts, providers=["CPUExecutionProvider"]
            )
            self.past_sess = ort.InferenceSession(
                str(self.source_onnx_dir / "decoder_with_past_model.onnx"), opts, providers=["CPUExecutionProvider"]
            )
            self._past_kv_names = [
                inp.name for inp in self.past_sess.get_inputs() if inp.name != "input_ids"
            ]
            self._dec_out_names = [out.name for out in self.dec_sess.get_outputs()]
            self._past_out_names = [out.name for out in self.past_sess.get_outputs()]

        self._row_idx = 0
        self._buffer: list[dict[str, np.ndarray]] = []
        self._buf_idx = 0

        self.record_count = 0
        self.decoder_positions: list[int] = []
        self.cache_lengths: list[int] = []

    def _resolve_audio(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (REPO_ROOT / p)

    def _populate_next_utterance(self) -> bool:
        if self._row_idx >= len(self.manifest_rows):
            return False
        row = self.manifest_rows[self._row_idx]
        self._row_idx += 1

        sample = load_audio_16k_mono(self._resolve_audio(row["audio_path"]))
        inputs = self.processor(sample.waveform, sampling_rate=sample.sample_rate, return_tensors="np")
        input_features = inputs["input_features"].astype(np.float32, copy=False)

        if self.graph_kind == "encoder":
            self._buffer = [{"input_features": input_features}]
            self._buf_idx = 0
            return True

        assert self.enc_sess is not None
        enc_hidden = self.enc_sess.run(None, {"input_features": input_features})[0]
        init_ids = np.array([[50257, 50362]], dtype=np.int64)

        if self.graph_kind == "decoder":
            self._buffer = [{"input_ids": init_ids, "encoder_hidden_states": enc_hidden}]
            self._buf_idx = 0
            return True

        assert self.dec_sess is not None and self.past_sess is not None
        dec_outs = self.dec_sess.run(
            None,
            {"input_ids": init_ids, "encoder_hidden_states": enc_hidden},
        )
        logits = dec_outs[0]
        kv_state: dict[str, np.ndarray] = {}
        for out_name, val in zip(self._dec_out_names[1:], dec_outs[1:]):
            kv_state[out_name.replace("present.", "past_key_values.", 1)] = val

        next_tok = int(np.argmax(logits[0, -1, :]))
        snapshots: list[tuple[int, int, dict[str, np.ndarray]]] = []
        step_idx = 0
        while next_tok != 50256 and step_idx < self.max_new_tokens:
            step_ids = np.array([[next_tok]], dtype=np.int64)
            feed: dict[str, np.ndarray] = {"input_ids": step_ids}
            for kname in self._past_kv_names:
                feed[kname] = kv_state[kname]

            past_seq_len = int(kv_state["past_key_values.0.decoder.key"].shape[2])
            snapshots.append((step_idx, past_seq_len, feed))

            p_outs = self.past_sess.run(None, feed)
            logits = p_outs[0]
            for out_name, val in zip(self._past_out_names[1:], p_outs[1:]):
                kv_state[out_name.replace("present.", "past_key_values.", 1)] = val

            next_tok = int(np.argmax(logits[0, -1, :]))
            step_idx += 1

        if not snapshots:
            return self._populate_next_utterance()

        if len(snapshots) <= self.max_cached_steps:
            chosen = set(range(len(snapshots)))
        else:
            chosen = {int(i) for i in np.linspace(0, len(snapshots) - 1, num=self.max_cached_steps, dtype=int)}

        self._buffer = []
        for s_idx, p_len, feed_dict in snapshots:
            if s_idx in chosen:
                self._buffer.append(feed_dict)
                self.decoder_positions.append(s_idx)
                self.cache_lengths.append(p_len)
        self._buf_idx = 0
        return bool(self._buffer)

    def get_next(self) -> dict[str, np.ndarray] | None:
        while self._buf_idx >= len(self._buffer):
            if not self._populate_next_utterance():
                return None
        item = self._buffer[self._buf_idx]
        self._buf_idx += 1
        self.record_count += 1
        return item

    def rewind(self) -> None:
        self._row_idx = 0
        self._buffer = []
        self._buf_idx = 0

    def reset(self) -> None:
        self.rewind()
