"""Reconstruction backends behind the frozen ``base.py`` contract.

``base.py`` is developer-owned; ``backends/**`` is owned by the reconstruction
specialist and registers its backends by being imported. Importing a backend module must not pull
GPU libraries at module level, but it still costs something, so the import is **lazy**:
``load_backends()`` is called by the wrapper functions below and by the CLI before it looks up a
backend name.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from .base import (
    CONTRACT_VERSION,
    BackendUnavailable,
    DatasetMetadata,
    ExtrinsicConvention,
    Intrinsics,
    MaskState,
    ReconstructionBackend,
    ReconstructionError,
    ReconstructionInput,
    ReconstructionResult,
    ReconstructionStats,
    ScaleStatus,
    View,
    register_backend,
)
from .base import available_backends as _available_backends
from .base import get_backend as _get_backend

_BACKENDS_PACKAGE = "obj3d.reconstruction.backends"
_loaded = False


def load_backends(force: bool = False) -> None:
    """Import the built-in backend package once so ``@register_backend`` runs.

    Missing optional dependencies must not make the whole package unimportable: the backends
    package itself only imports modules that register themselves, and the heavy GPU imports live
    inside ``run``. If the import fails, the exception propagates — a backend that cannot even be
    imported is a real problem, not something to hide (``get_backend`` would otherwise report
    "unknown backend", which is misleading).
    """
    global _loaded
    if _loaded and not force:
        return
    importlib.import_module(_BACKENDS_PACKAGE)
    _loaded = True


def available_backends() -> dict[str, tuple[bool, str]]:
    """Registered backends and whether each can run here (imports them on first call)."""
    load_backends()
    return _available_backends()


def get_backend(name: str, config: Mapping[str, Any] | None = None) -> ReconstructionBackend:
    """Instantiate a registered backend, checking availability."""
    load_backends()
    return _get_backend(name, config)


__all__ = [
    "CONTRACT_VERSION",
    "BackendUnavailable",
    "DatasetMetadata",
    "ExtrinsicConvention",
    "Intrinsics",
    "MaskState",
    "ReconstructionBackend",
    "ReconstructionError",
    "ReconstructionInput",
    "ReconstructionResult",
    "ReconstructionStats",
    "ScaleStatus",
    "View",
    "available_backends",
    "get_backend",
    "load_backends",
    "register_backend",
]
