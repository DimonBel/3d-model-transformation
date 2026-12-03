"""Reconstruction backends behind the frozen ``base.py`` contract.

``base.py`` is developer-owned (AGENTS.md §3). ``backends/**`` is owned by the reconstruction
specialist and is intentionally empty in this build.
"""

from __future__ import annotations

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
    available_backends,
    get_backend,
    register_backend,
)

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
    "register_backend",
]
