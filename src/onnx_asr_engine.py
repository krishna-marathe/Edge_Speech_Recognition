"""Reusable ONNX Runtime Whisper inference engine implementing ASREngine."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import onnxruntime as ort
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
import torch
from transformers import WhisperProcessor

from src.asr_engine import ASREngine, InferenceResult, load_audio_16k_mono


class ONNXWhisperEngine(ASREngine):
    """FP32 ONNX Runtime Whisper inference engine via Optimum ORTModelForSpeechSeq2Seq."""

    def __init__(
        self,
        model_dir: str | Path,
        cpu_threads: int = 4,
        inter_op_threads: int = 1,
        allow_spinning: bool = False,
        sampling_rate: int = 16000,
        min_duration_s: float = 0.01,
        max_duration_s: float = 30.0,
        max_new_tokens: int = 224,
        use_cache: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = "cpu"
        self.cpu_threads = int(cpu_threads)
        self.inter_op_threads = int(inter_op_threads)
        self.allow_spinning = bool(allow_spinning)
        self.sampling_rate = int(sampling_rate)
        self.min_duration_s = float(min_duration_s)
        self.max_duration_s = float(max_duration_s)
        self.max_new_tokens = int(max_new_tokens)
        self.use_cache = bool(use_cache)

        self.processor: WhisperProcessor | None = None
        self.model: ORTModelForSpeechSeq2Seq | None = None
        self.load_time_s: float | None = None
        self._generation_kwargs: dict[str, Any] = {}
        self._session_settings: dict[str, Any] = {}

    def _build_session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.cpu_threads
        opts.inter_op_num_threads = self.inter_op_threads
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if not self.allow_spinning:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self._session_settings = {
            "provider": "CPUExecutionProvider",
            "intra_op_num_threads": self.cpu_threads,
            "inter_op_num_threads": self.inter_op_threads,
            "allow_spinning": self.allow_spinning,
            "execution_mode": "ORT_SEQUENTIAL",
            "graph_optimization_level": "ORT_ENABLE_ALL",
            "use_io_binding": False,
        }
        return opts

    def load(self) -> float:
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"ONNX model directory not found: {self.model_dir}")

        sess_opts = self._build_session_options()
        t0 = time.perf_counter()

        processor = WhisperProcessor.from_pretrained(self.model_dir, local_files_only=True)
        model = ORTModelForSpeechSeq2Seq.from_pretrained(
            self.model_dir,
            local_files_only=True,
            provider="CPUExecutionProvider",
            session_options=sess_opts,
            use_io_binding=False,
        )

        self.load_time_s = time.perf_counter() - t0
        self.processor = processor
        self.model = model
        self._generation_kwargs = {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": self.max_new_tokens,
            "use_cache": self.use_cache,
        }
        self._verify_onnx_sessions()
        return self.load_time_s

    def _verify_onnx_sessions(self) -> None:
        _, model = self._ensure_loaded()
        sessions = []
        for attr in ("encoder", "decoder", "decoder_with_past"):
            comp = getattr(model, attr, None)
            if comp is not None and hasattr(comp, "session"):
                sessions.append((attr, comp.session))
        if not sessions:
            raise RuntimeError("No ONNX Runtime InferenceSession instances found on ORTModelForSpeechSeq2Seq.")
        for name, sess in sessions:
            if not isinstance(sess, ort.InferenceSession):
                raise RuntimeError(f"Component '{name}' is not an ort.InferenceSession.")
            providers = sess.get_providers()
            if "CPUExecutionProvider" not in providers:
                raise RuntimeError(f"Component '{name}' missing CPUExecutionProvider: {providers}")

    def _ensure_loaded(self) -> tuple[WhisperProcessor, ORTModelForSpeechSeq2Seq]:
        if self.processor is None or self.model is None:
            raise RuntimeError("ONNX engine is not loaded. Call load() first.")
        return self.processor, self.model

    def warm_up(self, audio_path: str | Path, iterations: int = 3) -> None:
        self._ensure_loaded()
        for _ in range(max(0, iterations)):
            _ = self.transcribe(audio_path)

    def transcribe(self, audio_path: str | Path) -> InferenceResult:
        processor, model = self._ensure_loaded()

        e2e_start = time.perf_counter()
        sample = load_audio_16k_mono(
            audio_path=audio_path,
            target_sr=self.sampling_rate,
            min_duration_s=self.min_duration_s,
            max_duration_s=self.max_duration_s,
        )

        inputs = processor(
            sample.waveform,
            sampling_rate=sample.sample_rate,
            return_tensors="pt",
            return_attention_mask=True,
        )

        inf_start = time.perf_counter()
        with torch.inference_mode():
            predicted_ids = model.generate(
                **inputs,
                **self._generation_kwargs,
            )
        inf_end = time.perf_counter()

        raw_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
        e2e_end = time.perf_counter()

        return InferenceResult(
            raw_text=raw_text,
            audio_duration_s=sample.duration_s,
            inference_latency_s=inf_end - inf_start,
            end_to_end_latency_s=e2e_end - e2e_start,
            token_count=int(predicted_ids.shape[-1]),
            device="cpu",
            precision="fp32",
        )

    def get_metadata(self) -> dict[str, Any]:
        _, model = self._ensure_loaded()
        gen_cfg = model.generation_config.to_dict() if model.generation_config is not None else {}

        session_providers: dict[str, list[str]] = {}
        for attr in ("encoder", "decoder", "decoder_with_past"):
            comp = getattr(model, attr, None)
            if comp is not None and hasattr(comp, "session"):
                session_providers[attr] = list(comp.session.get_providers())

        return {
            "backend": "onnxruntime",
            "model_dir": str(self.model_dir),
            "device": "cpu",
            "precision": "fp32",
            "load_time_s": self.load_time_s,
            "session_settings": dict(self._session_settings),
            "session_providers": session_providers,
            "effective_generation_kwargs": dict(self._generation_kwargs),
            "model_generation_config": gen_cfg,
        }
