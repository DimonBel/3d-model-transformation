"""Fixtures for reconstruction backend tests: COLMAP/CUDA availability + scenes."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from obj3d.reconstruction.backends.photogrammetry.runner import (
    colmap_version,
    find_colmap_binary,
)


def _colmap_binary() -> Path | None:
    return find_colmap_binary(None)


@pytest.fixture(scope="session")
def colmap_binary() -> Path:
    binary = _colmap_binary()
    if binary is None:
        pytest.skip("COLMAP executable not available (tools/colmap/bin/colmap.exe)")
    return binary


@pytest.fixture(scope="session")
def colmap_has_cuda(colmap_binary: Path) -> bool:
    try:
        proc = subprocess.run(
            [str(colmap_binary), "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "CUDA" in (proc.stdout + proc.stderr)


@pytest.fixture(scope="session")
def require_cuda(colmap_binary: Path, colmap_has_cuda: bool) -> None:
    if not shutil.which("nvidia-smi"):
        pytest.skip("nvidia-smi not found; dense PatchMatch needs a CUDA GPU")
    if not colmap_has_cuda:
        pytest.skip("installed COLMAP build has no CUDA; dense PatchMatch unavailable")


@pytest.fixture(scope="session")
def colmap_version_string(colmap_binary: Path) -> str:
    return colmap_version(str(colmap_binary))
