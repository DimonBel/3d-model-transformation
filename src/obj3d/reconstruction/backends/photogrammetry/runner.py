"""Subprocess execution for the photogrammetry backend: argv, logging, timing, peaks.

Every COLMAP invocation goes through :class:`CommandRunner`. It records the exact
argv, working directory, exit code, wall time, peak child RSS and peak GPU memory
(``nvidia-smi``), writes full stdout/stderr to files and a one-line JSON record to
``commands.jsonl``. A non-zero exit raises :class:`CommandError` carrying a stderr
tail so the stage fails with the real COLMAP message instead of a generic error.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import psutil

from obj3d.reconstruction.base import BackendUnavailable, ReconstructionError

_REPO_ROOT = Path(__file__).resolve().parents[5]
_BUNDLED_COLMAP = _REPO_ROOT / "tools" / "colmap" / "bin" / "colmap.exe"


class CommandError(ReconstructionError):
    """A COLMAP command exited non-zero (or timed out)."""

    def __init__(
        self,
        message: str,
        *,
        argv: Sequence[str],
        exit_code: int | None,
        log_path: Path | None,
        stderr_tail: str,
        timed_out: bool = False,
    ) -> None:
        detail = stderr_tail.strip() or "no stderr output"
        super().__init__(f"{message} ({detail})")
        self.message = message
        self.detail = detail
        self.argv = tuple(str(a) for a in argv)
        self.exit_code = exit_code
        self.log_path = log_path
        self.stderr_tail = stderr_tail
        self.timed_out = timed_out


@dataclass(slots=True)
class CommandLog:
    label: str
    argv: tuple[str, ...]
    cwd: str | None
    exit_code: int
    duration_s: float
    peak_rss_mb: float | None
    peak_vram_mb: float | None
    timed_out: bool
    stdout_tail: str
    stderr_tail: str
    stdout_path: Path
    stderr_path: Path

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "argv": list(self.argv),
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "duration_s": round(self.duration_s, 3),
            "peak_rss_mb": self.peak_rss_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "timed_out": self.timed_out,
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
        }


def find_colmap_binary(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    """Resolve the COLMAP executable without running it.

    Order: explicit path -> ``$COLMAP_BIN`` -> bundled ``tools/colmap/bin/colmap.exe``
    -> ``PATH``. Returns ``None`` when nothing exists; callers decide whether that
    is a hard error (``run``) or an availability reason (``is_available``).
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("COLMAP_BIN")
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(_BUNDLED_COLMAP)
    for candidate in candidates:
        candidate = candidate if candidate.is_absolute() else candidate.resolve()
        if candidate.is_file():
            return candidate
    found = shutil.which("colmap")
    return Path(found) if found else None


@lru_cache(maxsize=4)
def colmap_version(binary: str) -> str:
    """``COLMAP 4.2.1 (Commit ...)`` or ``"unknown"``. Never raises."""
    try:
        proc = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    text = (proc.stdout + proc.stderr).strip()
    match = re.search(r"COLMAP\s+([0-9][^\s]*)", text)
    return match.group(1) if match else "unknown"


@lru_cache(maxsize=1)
def _nvidia_smi() -> str | None:
    return shutil.which("nvidia-smi")


def _gpu_used_mb() -> float | None:
    binary = _nvidia_smi()
    if not binary:
        return None
    try:
        proc = subprocess.run(
            [
                binary,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "--id=0",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return float(proc.stdout.strip().splitlines()[0].split(",")[0])
    except (ValueError, IndexError):
        return None


def _safe_label(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")
    return cleaned or "command"


class CommandRunner:
    """Run COLMAP commands with structured logging and resource sampling."""

    def __init__(
        self,
        log_dir: Path,
        *,
        env: dict[str, str] | None = None,
        sample_interval_s: float = 0.5,
        tail_lines: int = 80,
        echo: bool = False,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._env = {**os.environ, **(env or {})}
        self.sample_interval_s = sample_interval_s
        self.tail_lines = tail_lines
        self.echo = echo
        self.jsonl_path = self.log_dir / "commands.jsonl"
        self.peak_rss_mb = 0.0
        self.peak_vram_mb = 0.0
        self._lock = threading.Lock()

    # -- public -------------------------------------------------------------------
    def run(
        self,
        argv: Sequence[str | os.PathLike[str]],
        label: str,
        *,
        cwd: Path | None = None,
        timeout_s: float | None = None,
        check: bool = True,
    ) -> CommandLog:
        args = [str(a) for a in argv]
        if not args:
            raise ValueError("empty argv")
        safe = _safe_label(label)
        stdout_path = self.log_dir / f"{safe}.stdout.log"
        stderr_path = self.log_dir / f"{safe}.stderr.log"
        stdout_tail: deque[str] = deque(maxlen=self.tail_lines)
        stderr_tail: deque[str] = deque(maxlen=self.tail_lines)
        stop = threading.Event()
        sample = {"rss": 0.0, "vram": 0.0}

        started = time.perf_counter()
        try:
            proc = subprocess.Popen(
                args,
                cwd=str(cwd) if cwd else None,
                env=self._env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            raise CommandError(
                f"could not start {args[0]}: {exc}",
                argv=args,
                exit_code=None,
                log_path=None,
                stderr_tail=str(exc),
            ) from exc

        out_thread = threading.Thread(
            target=self._pump,
            args=(proc.stdout, stdout_path, stdout_tail),
            name=f"colmap-stdout-{safe}",
            daemon=True,
        )
        err_thread = threading.Thread(
            target=self._pump,
            args=(proc.stderr, stderr_path, stderr_tail),
            name=f"colmap-stderr-{safe}",
            daemon=True,
        )
        sample_thread = threading.Thread(
            target=self._sample,
            args=(proc.pid, stop, sample),
            name=f"colmap-resource-{safe}",
            daemon=True,
        )
        out_thread.start()
        err_thread.start()
        sample_thread.start()

        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._terminate(proc)
            proc.wait(timeout=10)
        finally:
            stop.set()
            out_thread.join(timeout=5)
            err_thread.join(timeout=5)
            sample_thread.join(timeout=5)
            duration = time.perf_counter() - started
            if sample["rss"] == 0.0:
                sample["rss"] = self._final_rss(proc.pid)
            with self._lock:
                self.peak_rss_mb = max(self.peak_rss_mb, sample["rss"])
                self.peak_vram_mb = max(self.peak_vram_mb, sample["vram"])

        log = CommandLog(
            label=safe,
            argv=tuple(args),
            cwd=str(cwd) if cwd else None,
            exit_code=proc.returncode,
            duration_s=duration,
            peak_rss_mb=round(sample["rss"], 1) if sample["rss"] else None,
            peak_vram_mb=round(sample["vram"], 1) if sample["vram"] else None,
            timed_out=timed_out,
            stdout_tail="\n".join(stdout_tail),
            stderr_tail="\n".join(stderr_tail),
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
        self._append_jsonl(log)
        if self.echo:
            print(f"[{log.label}] exit={log.exit_code} {log.duration_s:.1f}s")
        if check and (log.exit_code != 0 or timed_out):
            reason = "timed out" if timed_out else f"exit {log.exit_code}"
            raise CommandError(
                f"COLMAP command {log.label!r} failed ({reason})",
                argv=args,
                exit_code=log.exit_code,
                log_path=stderr_path,
                stderr_tail=log.stderr_tail or log.stdout_tail,
                timed_out=timed_out,
            )
        return log

    # -- internals ----------------------------------------------------------------
    @staticmethod
    def _pump(stream, path: Path, tail: deque[str]) -> None:
        if stream is None:  # pragma: no cover - Popen always provides pipes here
            return
        with path.open("w", encoding="utf-8", errors="replace") as handle:
            for line in stream:
                handle.write(line)
                tail.append(line.rstrip("\n"))
        stream.close()

    def _sample(self, pid: int, stop: threading.Event, out: dict[str, float]) -> None:
        process = None
        try:
            process = psutil.Process(pid)
        except psutil.Error:
            process = None
        while not stop.wait(self.sample_interval_s):
            if process is not None:
                try:
                    rss = process.memory_info().rss / (1024 * 1024)
                    out["rss"] = max(out["rss"], rss)
                except psutil.Error:
                    process = None
            vram = _gpu_used_mb()
            if vram is not None:
                out["vram"] = max(out["vram"], vram)
        # final sample after the process ends
        if process is not None:
            try:
                out["rss"] = max(out["rss"], process.memory_info().rss / (1024 * 1024))
            except psutil.Error:
                pass
        vram = _gpu_used_mb()
        if vram is not None:
            out["vram"] = max(out["vram"], vram)

    @staticmethod
    def _final_rss(pid: int) -> float:
        try:
            return psutil.Process(pid).memory_info().rss / (1024 * 1024)
        except psutil.Error:
            return 0.0

    @staticmethod
    def _terminate(proc: subprocess.Popen[str]) -> None:
        try:
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                try:
                    child.kill()
                except psutil.Error:
                    pass
            parent.kill()
        except psutil.Error:
            try:
                proc.kill()
            except OSError:
                pass

    def _append_jsonl(self, log: CommandLog) -> None:
        with self._lock:
            with self.jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(log.as_dict(), ensure_ascii=False) + "\n")


def require_colmap(explicit: str | os.PathLike[str] | None = None) -> Path:
    binary = find_colmap_binary(explicit)
    if binary is None:
        raise BackendUnavailable(
            "COLMAP executable not found; set photogrammetry.colmap.binary, "
            f"$COLMAP_BIN, or install it at {_BUNDLED_COLMAP}"
        )
    return binary
