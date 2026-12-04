"""Reusable ASR inference engine interface and PyTorch Whisper FP32 implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path
import time
from typing import Any

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


@dataclass(frozen=True)
class AudioSample:
    """Validated mono 16 kHz float32 audio waveform."""

    waveform: np.ndarray
    sample_rate: int
    duration_s: float
    source_path: str


@dataclass(frozen=True)
class InferenceResult:
    """Single-utterance transcription and timing breakdown."""

    raw_text: str
    audio_duration_s: float
    inference_latency_s: float
    end_to_end_latency_s: float
    token_count: int
    device: str
    precision: str


def validate_audio_duration(duration_s: float, min_duration_s: float = 0.01, max_duration_s: float = 30.0) -> None:
    """Validate that audio duration is strictly positive and within Whisper's window."""
    if not np.isfinite(duration_s) or duration_s < min_duration_s or duration_s > max_duration_s:
        raise ValueError(
            f"Audio duration {duration_s:.4f}s is outside allowed range [{min_duration_s}, {max_duration_s}]s."
        )


def load_audio_16k_mono(
    audio_path: str | Path,
    target_sr: int = 16000,
    min_duration_s: float = 0.01,
    max_duration_s: float = 30.0,
) -> AudioSample:
    """Load audio with SoundFile, convert to mono float32, resample if needed, and validate duration."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    waveform, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if waveform.ndim == 2:
        waveform = np.mean(waveform, axis=1, dtype=np.float32)
    elif waveform.ndim != 1:
        raise ValueError(f"Unexpected audio array shape {waveform.shape} for {path}")

    waveform = np.ascontiguousarray(waveform, dtype=np.float32)

    if sr != target_sr:
        import librosa

        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr).astype(np.float32, copy=False)
        sr = target_sr

    duration_s = float(len(waveform)) / float(sr)
    validate_audio_duration(duration_s, min_duration_s=min_duration_s, max_duration_s=max_duration_s)

    return AudioSample(
        waveform=waveform,
        sample_rate=sr,
        duration_s=duration_s,
        source_path=str(path),
    )


class ASREngine(ABC):
    """Backend-agnostic ASR inference interface for PyTorch and future ONNX Runtime engines."""

    @abstractmethod
    def load(self) -> float:
        """Load model/processor and return model load time in seconds."""

    @abstractmethod
    def warm_up(self, audio_path: str | Path, iterations: int = 3) -> None:
        """Run untimed warm-up iterations."""

    @abstractmethod
    def transcribe(self, audio_path: str | Path) -> InferenceResult:
        """Run end-to-end transcription and return raw text with separate timing breakdowns."""

    @abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """Return runtime, precision, generation config, and parameter metadata."""


class PyTorchWhisperEngine(ASREngine):
    """Strict FP32 PyTorch Whisper inference engine."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "cpu",
        cpu_threads: int = 4,
        sampling_rate: int = 16000,
        min_duration_s: float = 0.01,
        max_duration_s: float = 30.0,
        max_new_tokens: int = 224,
        disable_tf32: bool = True,
        float32_matmul_precision: str = "highest",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device.lower()
        if self.device not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported device '{device}'. Expected 'cpu' or 'cuda'.")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

        self.cpu_threads = int(cpu_threads)
        self.sampling_rate = int(sampling_rate)
        self.min_duration_s = float(min_duration_s)
        self.max_duration_s = float(max_duration_s)
        self.max_new_tokens = int(max_new_tokens)
        self.disable_tf32 = bool(disable_tf32)
        self.float32_matmul_precision = str(float32_matmul_precision)

        self.processor: WhisperProcessor | None = None
        self.model: WhisperForConditionalGeneration | None = None
        self.load_time_s: float | None = None
        self._generation_kwargs: dict[str, Any] = {}
        self._backend_precision_settings: dict[str, Any] = {}

    def _configure_runtime(self) -> None:
        torch.set_num_threads(self.cpu_threads)
        if self.disable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision(self.float32_matmul_precision)

        self._backend_precision_settings = {
            "cpu_threads": torch.get_num_threads(),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        }

    def _sync_if_cuda(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()

    def load(self) -> float:
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        self._configure_runtime()
        self._sync_if_cuda()
        t0 = time.perf_counter()

        processor = WhisperProcessor.from_pretrained(self.model_dir)
        model = WhisperForConditionalGeneration.from_pretrained(self.model_dir).float()
        model.eval()

        # Strict FP32 validation before moving to target device
        non_fp32 = [
            (name, str(param.dtype))
            for name, param in model.named_parameters()
            if param.dtype != torch.float32
        ]
        if non_fp32:
            raise RuntimeError(f"Expected all FP32 parameters, found: {non_fp32[:5]}")

        model = model.to(self.device)
        self._sync_if_cuda()
        self.load_time_s = time.perf_counter() - t0

        self.processor = processor
        self.model = model
        self._generation_kwargs = {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": self.max_new_tokens,
        }
        return self.load_time_s

    def _ensure_loaded(self) -> tuple[WhisperProcessor, WhisperForConditionalGeneration]:
        if self.processor is None or self.model is None:
            raise RuntimeError("Engine is not loaded. Call load() first.")
        return self.processor, self.model

    def warm_up(self, audio_path: str | Path, iterations: int = 3) -> None:
        self._ensure_loaded()
        for _ in range(max(0, iterations)):
            _ = self.transcribe(audio_path)

    def transcribe(self, audio_path: str | Path) -> InferenceResult:
        processor, model = self._ensure_loaded()

        self._sync_if_cuda()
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
        device_inputs = {k: v.to(self.device) for k, v in inputs.items()}

        self._sync_if_cuda()
        inf_start = time.perf_counter()

        with torch.inference_mode():
            predicted_ids = model.generate(
                **device_inputs,
                **self._generation_kwargs,
            )

        self._sync_if_cuda()
        inf_end = time.perf_counter()

        raw_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

        self._sync_if_cuda()
        e2e_end = time.perf_counter()

        return InferenceResult(
            raw_text=raw_text,
            audio_duration_s=sample.duration_s,
            inference_latency_s=inf_end - inf_start,
            end_to_end_latency_s=e2e_end - e2e_start,
            token_count=int(predicted_ids.shape[-1]),
            device=self.device,
            precision="fp32",
        )

    def get_metadata(self) -> dict[str, Any]:
        _, model = self._ensure_loaded()
        total_params = sum(p.numel() for p in model.parameters())
        weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        gen_cfg = model.generation_config.to_dict() if model.generation_config is not None else {}

        return {
            "backend": "pytorch",
            "model_dir": str(self.model_dir),
            "device": self.device,
            "precision": "fp32",
            "parameter_count": int(total_params),
            "weight_bytes": int(weight_bytes),
            "load_time_s": self.load_time_s,
            "backend_precision_settings": asdict_safe(self._backend_precision_settings),
            "effective_generation_kwargs": dict(self._generation_kwargs),
            "model_generation_config": gen_cfg,
        }


def asdict_safe(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    return obj
