"""Resource sampling for stage statistics.

Sampler precedence for VRAM: torch's own allocator if torch is importable and CUDA is available
(cheap, exact for our own kernels), otherwise ``nvidia-smi`` sampled in a thread (works for
out-of-process work such as COLMAP). The sampler used is recorded in ``stats.json`` so a benchmark
can tell a real peak from a sampled one (ARCHITECTURE.md §8.3).
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import psutil

_NVIDIA_SMI = shutil.which("nvidia-smi")


def _query_nvidia_smi() -> tuple[float | None, float | None, str | None]:
    """(used_mib, util_pct, gpu_name) or (None, None, None) when unavailable."""
    if not _NVIDIA_SMI:
        return None, None, None
    try:
        out = subprocess.run(
            [
                _NVIDIA_SMI,
                "--query-gpu=memory.used,utilization.gpu,name",
                "--format=csv,noheader,nounits",
                "--id=0",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - environment dependent
        return None, None, None
    if out.returncode != 0:
        return None, None, None
    line = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        return None, None, None
    try:
        used = float(parts[0])
        util = float(parts[1])
    except ValueError:
        return None, None, None
    name = parts[2] if len(parts) > 2 else None
    return used, util, name


def _torch_vram_mb() -> float | None:
    try:  # optional dependency; absent in the base tier
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        if not torch.cuda.is_available():  # pragma: no cover - CPU-only machines
            return None
        return float(torch.cuda.max_memory_allocated(0)) / (1024 * 1024)
    except Exception:  # pragma: no cover
        return None


@dataclass
class Meter:
    """Measures wall time, peak RSS/CPU and peak VRAM for one stage."""

    interval_s: float = 0.5
    _process: psutil.Process = field(default_factory=psutil.Process, init=False, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    started_at: float = 0.0
    peak_rss_mb: float = 0.0
    peak_cpu_pct: float = 0.0
    peak_vram_mb: float = 0.0
    peak_gpu_util_pct: float = 0.0
    baseline_vram_mb: float = 0.0
    gpu_name: str | None = None
    samples: int = 0
    sampler: str = "none"
    _ended_at: float | None = None

    # -- lifecycle -----------------------------------------------------------------
    def start(self) -> "Meter":
        self._process.cpu_percent(None)  # prime the counter
        used, util, name = _query_nvidia_smi()
        if used is not None:
            self.baseline_vram_mb = used
            self.peak_vram_mb = used
            self.sampler = "nvidia-smi"
            self.gpu_name = name
        elif _torch_vram_mb() is not None:  # pragma: no cover - needs torch+CUDA
            self.sampler = "torch"
            self.peak_vram_mb = float(_torch_vram_mb() or 0.0)
        self.started_at = time.perf_counter()
        self._thread = threading.Thread(target=self._sample_loop, name="obj3d-meter", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> "Meter":
        self._ended_at = time.perf_counter()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()  # final sample
        return self

    def __enter__(self) -> "Meter":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- sampling -------------------------------------------------------------------
    def _rss_mb(self) -> float:
        """RSS of this process **plus its children** (COLMAP runs as subprocesses).

        Sampling only the parent under-reported peak memory by an order of magnitude for stages
        that shell out (reconstruct: 161 MB parent, several GB in COLMAP children).
        """
        total = self._process.memory_info().rss
        try:
            for child in self._process.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except psutil.Error:  # child exited between listing and reading
                    continue
        except psutil.Error:  # pragma: no cover
            pass
        return total / (1024 * 1024)

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample_once()

    def _sample_once(self) -> None:
        try:
            rss = self._rss_mb()
            cpu = self._process.cpu_percent(None)
        except psutil.Error:  # pragma: no cover
            return
        with self._lock:
            self.samples += 1
            self.peak_rss_mb = max(self.peak_rss_mb, rss)
            self.peak_cpu_pct = max(self.peak_cpu_pct, cpu)
            if self.sampler == "nvidia-smi":
                used, util, name = _query_nvidia_smi()
                if used is not None:
                    self.peak_vram_mb = max(self.peak_vram_mb, used)
                    self.gpu_name = self.gpu_name or name
                if util is not None:
                    self.peak_gpu_util_pct = max(self.peak_gpu_util_pct, util)
            elif self.sampler == "torch":  # pragma: no cover
                vram = _torch_vram_mb()
                if vram is not None:
                    self.peak_vram_mb = max(self.peak_vram_mb, vram)

    # -- reporting ------------------------------------------------------------------
    @property
    def runtime_s(self) -> float:
        end = self._ended_at if self._ended_at is not None else time.perf_counter()
        return round(end - self.started_at, 3)

    def as_dict(self, *, include_baseline: bool = True) -> dict[str, Any]:
        peak = round(self.peak_vram_mb, 1) if self.peak_vram_mb else None
        data: dict[str, Any] = {
            "runtime_s": self.runtime_s,
            "peak_rss_mb": round(self.peak_rss_mb, 1) if self.peak_rss_mb else None,
            "peak_vram_mb": peak,
            "peak_cpu_pct": round(self.peak_cpu_pct, 1) if self.peak_cpu_pct else None,
            "peak_gpu_util_pct": round(self.peak_gpu_util_pct, 1) if self.peak_gpu_util_pct else None,
            "rss_includes_children": True,
            "gpu": {
                "name": self.gpu_name,
                "sampler": self.sampler,
                "interval_s": self.interval_s,
                "samples": self.samples,
            },
        }
        if include_baseline and self.baseline_vram_mb:
            data["gpu"]["baseline_mb"] = round(self.baseline_vram_mb, 1)
        return data


def gpu_snapshot() -> dict[str, Any]:
    """One-shot GPU info for ``doctor`` and metadata."""
    used, util, name = _query_nvidia_smi()
    info: dict[str, Any] = {"name": name, "memory_used_mb": used, "util_pct": util}
    try:
        import torch  # type: ignore[import-not-found]

        info["torch"] = getattr(torch, "__version__", None)
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["device_name"] = props.name
            info["total_memory_mb"] = round(props.total_memory / (1024 * 1024), 1)
            info["capability"] = f"{props.major}.{props.minor}"
    except Exception as exc:  # pragma: no cover - torch absent is the normal base-tier case
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
    return info
