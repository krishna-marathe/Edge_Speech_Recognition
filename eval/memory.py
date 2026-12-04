"""CPU RSS and CUDA VRAM memory measurement utilities."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import os
import threading
import time
from typing import Any

import psutil
import torch


def get_process_rss_bytes() -> int:
    """Return current process Resident Set Size (CPU RAM) in bytes."""
    return int(psutil.Process(os.getpid()).memory_info().rss)


def get_cuda_memory_snapshot(device: str) -> dict[str, int | float | None]:
    """Return current CUDA VRAM allocated, peak allocated, and reserved memory in bytes."""
    if device != "cuda" or not torch.cuda.is_available():
        return {
            "cuda_allocated_bytes": None,
            "cuda_peak_allocated_bytes": None,
            "cuda_reserved_bytes": None,
            "cuda_peak_reserved_bytes": None,
        }

    return {
        "cuda_allocated_bytes": int(torch.cuda.memory_allocated()),
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_reserved_bytes": int(torch.cuda.memory_reserved()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def reset_cuda_peak_memory(device: str) -> None:
    """Reset CUDA peak memory statistics at a measurement boundary."""
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


@dataclass
class MemoryReport:
    """Structured CPU RAM and GPU VRAM measurement summary."""

    rss_before_load_bytes: int
    rss_after_load_bytes: int
    rss_sampled_peak_bytes: int
    rss_sample_interval_s: float
    rss_sample_count: int
    rss_limitation_note: str
    cuda_allocated_after_load_bytes: int | None
    cuda_peak_allocated_bytes: int | None
    cuda_reserved_bytes: int | None
    cuda_peak_reserved_bytes: int | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rss_before_load_mb"] = round(self.rss_before_load_bytes / 1e6, 3)
        data["rss_after_load_mb"] = round(self.rss_after_load_bytes / 1e6, 3)
        data["rss_sampled_peak_mb"] = round(self.rss_sampled_peak_bytes / 1e6, 3)
        if self.cuda_peak_allocated_bytes is not None:
            data["cuda_peak_allocated_mb"] = round(self.cuda_peak_allocated_bytes / 1e6, 3)
        else:
            data["cuda_peak_allocated_mb"] = None
        if self.cuda_peak_reserved_bytes is not None:
            data["cuda_peak_reserved_mb"] = round(self.cuda_peak_reserved_bytes / 1e6, 3)
        else:
            data["cuda_peak_reserved_mb"] = None
        return data


class RSSSampler:
    """Background thread that periodically polls process RSS to observe sampled peak RAM."""

    def __init__(self, interval_s: float = 0.02) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be positive.")
        self.interval_s = float(interval_s)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss_bytes: int = get_process_rss_bytes()
        self.sample_count: int = 0

    def _poll(self) -> None:
        proc = psutil.Process(os.getpid())
        while not self._stop_event.is_set():
            rss = int(proc.memory_info().rss)
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            self.sample_count += 1
            time.sleep(self.interval_s)

    def __enter__(self) -> "RSSSampler":
        self.peak_rss_bytes = get_process_rss_bytes()
        self.sample_count = 1
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        final_rss = get_process_rss_bytes()
        if final_rss > self.peak_rss_bytes:
            self.peak_rss_bytes = final_rss
        self.sample_count += 1
