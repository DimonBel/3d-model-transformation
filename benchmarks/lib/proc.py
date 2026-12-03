"""Subprocess runner with resource sampling (PROTOCOL.md §4.5).

Honest about what this machine can measure without extra packages:

- peak VRAM: ``nvidia-smi`` sampled at 0.5 s (device-wide; the idle baseline is recorded so a
  display/other workload can be subtracted).
- free system RAM: ``GlobalMemoryStatusEx`` via ctypes (no psutil needed) — used for the contention
  check that decides whether a timing row is valid.
- peak RSS, per-process CPU %, GPU %: ``None`` when psutil is absent. A ``None`` becomes an empty
  CSV field plus a reason in the record. **Nothing is estimated.**
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

SAMPLE_INTERVAL_S = 0.5
FREE_RAM_THRESHOLD_GB = 8.0


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def free_ram_gb() -> float | None:
    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return round(status.ullAvailPhys / (1024 ** 3), 2)
    except (AttributeError, OSError):
        return None


def total_ram_gb() -> float | None:
    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return round(status.ullTotalPhys / (1024 ** 3), 2)
    except (AttributeError, OSError):
        return None


def vram_used_mb() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        return float(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def count_python_processes() -> int | None:
    """Coarse contention signal: how many python.exe processes exist besides this one."""
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=20)
        if out.returncode != 0:
            return None
        rows = [ln for ln in out.stdout.splitlines() if ln.strip()]
        return max(len(rows) - 1, 0)  # minus this sampler's own interpreter
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class RunResult:
    command: str
    exit_code: int
    wall_s: float
    log_path: str
    samples: int = 0
    peak_vram_mb: float | None = None
    idle_vram_mb: float | None = None
    peak_vram_delta_mb: float | None = None
    peak_rss_mb: float | None = None
    cpu_pct_mean: float | None = None
    gpu_pct_peak: float | None = None
    started_utc: str = ""
    finished_utc: str = ""
    contention: dict = field(default_factory=dict)
    unavailable: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sampler(stop: threading.Event, out: dict, interval: float) -> None:
    vram: list[float] = []
    while not stop.wait(interval):
        value = vram_used_mb()
        if value is not None:
            vram.append(value)
        out["samples"] = len(vram)
    out["vram"] = vram


def run_pipeline(cmd: list[str], cwd: Path, log_path: Path, env: dict | None = None,
                 interval: float = SAMPLE_INTERVAL_S) -> RunResult:
    """Run `cmd`, stream combined output to `log_path`, sample resources at `interval`."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    unavailable: list[str] = []
    idle_vram = vram_used_mb()
    free_start = free_ram_gb()
    py_procs = count_python_processes()
    if idle_vram is None:
        unavailable.append("nvidia-smi unavailable -> peak VRAM unknown")
    if py_procs is None:
        unavailable.append("tasklist unavailable -> concurrent-process count unknown")
    try:
        import psutil  # noqa: F401
    except ImportError:
        unavailable.append("psutil missing -> peak RSS and per-process CPU% unknown")

    contention = {
        "free_ram_gb_start": free_start,
        "total_ram_gb": total_ram_gb(),
        "free_ram_threshold_gb": FREE_RAM_THRESHOLD_GB,
        "other_python_processes": py_procs,
        "ok": (free_start is None or free_start >= FREE_RAM_THRESHOLD_GB),
    }

    started = _utc_now()
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT, env=env)
        stop = threading.Event()
        sampled: dict = {}
        thread = threading.Thread(target=_sampler, args=(stop, sampled, interval), daemon=True)
        thread.start()
        try:
            code = proc.wait()
        finally:
            stop.set()
            thread.join(timeout=5)
    wall = round(time.monotonic() - t0, 3)
    vram = sampled.get("vram") or []
    result = RunResult(
        command=" ".join(cmd), exit_code=code, wall_s=wall,
        log_path=log_path.as_posix(), samples=sampled.get("samples", 0),
        peak_vram_mb=max(vram) if vram else None, idle_vram_mb=idle_vram,
        peak_vram_delta_mb=(max(vram) - idle_vram) if vram and idle_vram is not None else None,
        started_utc=started, finished_utc=_utc_now(), contention=contention,
        unavailable=unavailable)
    return result


def tail(path: Path, n: int = 40) -> str:
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n:])


#: Pipeline exit codes (ARCHITECTURE.md §6) mapped to the PROTOCOL §7.1 status enum + a reason.
PIPELINE_EXIT_MEANING = {
    0: ("ok", "pipeline exited 0"),
    2: ("invalid", "pipeline usage/config error (harness bug or bad config)"),
    3: ("crash", "a stage failed"),
    4: ("blocked", "environment/doctor failure (missing COLMAP, weights, CUDA)"),
    5: ("blocked", "needs user confirmation (ambiguous identity / no target)"),
}
