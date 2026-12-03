"""Model runtime helpers: device policy, local weight directories, VRAM accounting.

Policy (ARCHITECTURE.md §5.2, task 1b):
  * ``run.device: auto`` uses CUDA when available, otherwise CPU — but the fallback is *recorded*
    in the stage stats and logged at WARNING, never silent.
  * weights are loaded from ``weights/<key>/`` (written by ``scripts/fetch_weights.py``); when a
    local directory is used the Hub is forced offline so a stage cannot silently download.
  * VRAM is reported twice: the process sampler (``Meter.peak_vram_mb``) and torch's own allocator
    peak (``counters.torch_peak_mb``), because the sampler includes the desktop.
"""

from __future__ import annotations

import os
from pathlib import Path

from .config import REPO_ROOT
from .errors import EnvironmentProblem


def weights_root() -> Path:
    return REPO_ROOT / "weights"


def resolve_device(requested: str | None) -> tuple[str, str | None]:
    """Return ``(device, fallback_reason)``.

    ``fallback_reason`` is non-None only when the caller asked for CUDA (or auto) and we ended up
    on CPU; stages must put it in their stats and log it.
    """
    want = (requested or "auto").lower()
    if want == "cpu":
        return "cpu", None
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - torch is in the [gpu] tier
        if want == "cuda":
            raise EnvironmentProblem(f"run.device=cuda but torch cannot be imported: {exc}") from exc
        return "cpu", f"torch not importable ({type(exc).__name__})"
    if torch.cuda.is_available():
        return "cuda", None
    if want == "cuda":
        raise EnvironmentProblem("run.device=cuda but torch.cuda.is_available() is False")
    return "cpu", "torch.cuda.is_available() is False"


def local_model_dir(key: str) -> Path | None:
    """``weights/<key>`` if it looks like a complete HF snapshot, else None."""
    candidate = weights_root() / key
    if (candidate / "config.json").is_file():
        return candidate
    return None


def resolve_model(key: str, repo_id: str) -> str:
    """Prefer the local snapshot (offline); fall back to the Hub id with the cache online."""
    local = local_model_dir(key)
    if local is not None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        return str(local)
    return repo_id


def require_local_model(key: str, repo_id: str) -> str:
    """Strict variant used by stages: refuse to touch the network mid-run."""
    local = local_model_dir(key)
    if local is None:
        raise EnvironmentProblem(
            f"weights for '{key}' not found in weights/{key}/ — run "
            f"`python scripts/fetch_weights.py --only {key}` (repo {repo_id})"
        )
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return str(local)


# -- VRAM helpers ---------------------------------------------------------------------------


def torch_peak_reset() -> None:
    try:
        import torch

        if torch.cuda.is_available():  # pragma: no cover - needs a GPU
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        return


def torch_peak_mb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():  # pragma: no cover
            return None
        return round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    except Exception:  # pragma: no cover - torch absent
        return None


def free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():  # pragma: no cover - needs a GPU
            torch.cuda.empty_cache()
    except Exception:
        return
