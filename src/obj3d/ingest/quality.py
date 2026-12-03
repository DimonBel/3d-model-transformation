"""Image quality measurements used by ingest (and later by preprocess).

Everything here is deterministic and cheap: no models, no GPU.
"""

from __future__ import annotations

import cv2
import numpy as np


def blur_score(gray: np.ndarray) -> float:
    """Variance of the Laplacian. Higher = sharper. ~<60 is visibly soft at 1024 px."""
    if gray.size == 0:  # pragma: no cover - defensive
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def exposure_stats(gray: np.ndarray, *, clip_level: int = 2) -> dict[str, float]:
    """Mean luminance in [0,1] and the fraction of clipped pixels at either end."""
    total = float(gray.size)
    if total == 0:  # pragma: no cover
        return {"mean": 0.0, "clip_fraction": 0.0, "dark_fraction": 0.0, "bright_fraction": 0.0}
    dark = float(np.count_nonzero(gray <= clip_level)) / total
    bright = float(np.count_nonzero(gray >= 255 - clip_level)) / total
    return {
        "mean": float(gray.mean()) / 255.0,
        "clip_fraction": dark + bright,
        "dark_fraction": dark,
        "bright_fraction": bright,
    }


def quality_score(
    *,
    blur: float,
    clip_fraction: float,
    blur_min: float,
    clip_max: float,
) -> tuple[float, str | None]:
    """Map measurements to a [0,1] score plus an optional rejection reason.

    The score is a *product of normalised margins*, capped at 1: it is a ranking signal for
    preprocess, not a physical measurement. Reasons are advisory here — ingest records them,
    preprocess is what deactivates views (ARCHITECTURE.md §2 rows 1 and 5).
    """
    sharp = min(1.0, blur / blur_min) if blur_min > 0 else 1.0
    exposure = 1.0 if clip_max <= 0 else max(0.0, 1.0 - (clip_fraction / clip_max))
    score = float(max(0.0, min(1.0, sharp * exposure)))
    reason: str | None = None
    if blur < blur_min:
        reason = "blurry"
    elif clip_max > 0 and clip_fraction > clip_max:
        reason = "exposure"
    return score, reason
