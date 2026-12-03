"""Mask support: does a surface point project inside the object's mask in this view? (stage 9, F4).

This is the *projection* half of isolation. On its own it is not enough — background behind the
object also projects inside the mask — which is why ``visibility.py`` adds the z-buffer test and the
stage keeps a face only when both agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

USABLE_MASK_STATES = {"clean", "partial", "occluded"}


@dataclass(slots=True)
class ViewFrame:
    """One registered view: camera + (optional) object mask in original pixels."""

    view_id: int
    image_name: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int
    mask: np.ndarray | None = None

    @property
    def has_mask(self) -> bool:
        return self.mask is not None


def load_mask(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as image:
            array = np.asarray(image.convert("L"), dtype=np.uint8)
    except OSError:  # pragma: no cover - corrupt mask
        return None
    return array > 127


def build_frames(
    *,
    camera_models: dict[str, Any],
    masks: dict[str, Any],
    mask_dir: Path,
    excluded: Iterable[str] = (),
) -> list[ViewFrame]:
    """Registered, non-excluded views with their masks (``None`` when the view has no mask)."""
    excluded = set(excluded)
    mask_rows = {row["image_name"]: row for row in masks.get("views", [])}
    frames: list[ViewFrame] = []
    for row in camera_models.get("views", []):
        name = row["image_name"]
        if name in excluded or not row.get("registered", True):
            continue
        mask_row = mask_rows.get(name) or {}
        mask = None
        if mask_row.get("mask_path") and mask_row.get("mask_state") in USABLE_MASK_STATES:
            candidate = Path(mask_dir) / Path(mask_row["mask_path"]).name
            mask = load_mask(candidate)
        frames.append(
            ViewFrame(
                view_id=int(row.get("view_id", len(frames))),
                image_name=name,
                K=np.asarray(row["K"], dtype=np.float64),
                R=np.asarray(row["R_wc"], dtype=np.float64),
                t=np.asarray(row["t_wc"], dtype=np.float64),
                width=int(row["width"]),
                height=int(row["height"]),
                mask=mask,
            )
        )
    return frames


def project(points: np.ndarray, frame: ViewFrame) -> tuple[np.ndarray, np.ndarray]:
    """World points -> pixels + depth (``z <= 0`` means behind the camera)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cam = points @ frame.R.T + frame.t
    depth = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = frame.K[0, 0] * cam[:, 0] / depth + frame.K[0, 2]
        v = frame.K[1, 1] * cam[:, 1] / depth + frame.K[1, 2]
    return np.stack([u, v], axis=1), depth


def in_image(uv: np.ndarray, width: int, height: int, margin: float = 0.0) -> np.ndarray:
    return (
        (uv[:, 0] >= margin)
        & (uv[:, 0] <= width - 1 - margin)
        & (uv[:, 1] >= margin)
        & (uv[:, 1] <= height - 1 - margin)
    )


def mask_support(centroids: np.ndarray, frames: list[ViewFrame]) -> dict[str, Any]:
    """Per-face vote counts: inside the object mask, and outside it (contamination evidence)."""
    centroids = np.asarray(centroids, dtype=np.float64).reshape(-1, 3)
    n_faces = len(centroids)
    inside = np.zeros(n_faces, dtype=np.int32)
    outside = np.zeros(n_faces, dtype=np.int32)
    checked = np.zeros(n_faces, dtype=np.int32)
    per_view: list[dict[str, Any]] = []

    for frame in frames:
        if not frame.has_mask:  # pragma: no cover - build_frames only attaches usable masks
            continue
        uv, depth = project(centroids, frame)
        valid = (depth > 1e-9) & in_image(uv, frame.width, frame.height)
        checked += valid.astype(np.int32)
        if not valid.any():
            per_view.append({"image_name": frame.image_name, "projected": 0, "inside": 0})
            continue
        xs = np.clip(uv[valid, 0].astype(np.int64), 0, frame.width - 1)
        ys = np.clip(uv[valid, 1].astype(np.int64), 0, frame.height - 1)
        hit = frame.mask[ys, xs]
        inside[valid] += hit.astype(np.int32)
        outside[valid] += (~hit).astype(np.int32)
        per_view.append(
            {
                "image_name": frame.image_name,
                "projected": int(valid.sum()),
                "inside": int(hit.sum()),
            }
        )

    return {
        "inside": inside,
        "outside": outside,
        "checked": checked,
        "mask_views": sum(1 for frame in frames if frame.has_mask),
        "per_view": per_view,
    }
