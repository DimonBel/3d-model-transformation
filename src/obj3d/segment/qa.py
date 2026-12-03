"""Mask quality assessment (ARCHITECTURE.md §2.3, task 1b "QA").

States are geometric facts, not vibes:
  * ``ABSENT``   — nothing segmented (no detection, empty mask);
  * ``PARTIAL``  — the mask touches the image border (the object continues off-frame);
  * ``OCCLUDED`` — the mask has large interior holes (something in front of the object);
  * ``CLEAN``    — none of the above.

``area_vs_box`` and ``box_ioa`` are reported but do **not** change the state: a loose box is a
detector problem, a border-touching mask is a geometry fact.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..detect.boxes import box_area, box_iou

CLEAN = "clean"
PARTIAL = "partial"
OCCLUDED = "occluded"
ABSENT = "absent"


def foreground(mask: np.ndarray) -> np.ndarray:
    """Boolean foreground, tolerant of 0/1 or 0/255 uint8 masks."""
    return np.asarray(mask) > 0


def mask_bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(foreground(mask))
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _holes_ratio(mask: np.ndarray) -> float:
    """Fraction of the mask's filled area that is a hole (occluder inside the silhouette)."""
    fg = foreground(mask).astype(np.uint8)
    if fg.sum() == 0:
        return 0.0
    # flood fill from the border on the background; anything background not reached is a hole
    h, w = fg.shape
    flood = fg.copy()
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask_ff, (0, 0), 1)
    holes = (flood == 0).sum()
    filled = int(fg.sum()) + int(holes)
    return float(holes / filled) if filled else 0.0


def _border_pixels(mask: np.ndarray) -> int:
    fg = foreground(mask)
    if fg.size == 0:
        return 0
    edge = np.concatenate([fg[0, :], fg[-1, :], fg[:, 0], fg[:, -1]])
    return int(edge.sum())


def state_for(
    mask: np.ndarray,
    *,
    box: list[float] | None,
    min_mask_pixels: int,
    min_border_px: int = 2,
    occluded_hole_ratio: float = 0.15,
) -> tuple[str, str | None]:
    fg = foreground(mask)
    area = int(fg.sum())
    if area == 0:
        return ABSENT, "empty_mask"
    if area < min_mask_pixels:
        return ABSENT, f"mask_too_small<{min_mask_pixels}px"
    if _border_pixels(mask) >= min_border_px:
        return PARTIAL, "touches_image_border"
    if _holes_ratio(mask) > occluded_hole_ratio:
        return OCCLUDED, "interior_holes"
    return CLEAN, None


def mask_metrics(
    mask: np.ndarray,
    *,
    box: list[float] | None,
    image_width: int,
    image_height: int,
    min_mask_pixels: int,
    box_area_range: tuple[float, float],
    occluded_hole_ratio: float = 0.15,
    min_border_px: int = 2,
) -> dict:
    """All QA numbers for one mask, plus the state it implies."""
    fg = foreground(mask)
    area = int(fg.sum())
    state, reason = state_for(
        mask,
        box=box,
        min_mask_pixels=min_mask_pixels,
        min_border_px=min_border_px,
        occluded_hole_ratio=occluded_hole_ratio,
    )
    area_ratio = area / float(max(1, image_width * image_height))
    ioa = None
    if box is not None and box_area(box) > 0:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        inside = fg[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
        ioa = float(inside.sum()) / float(max(1, int((x1 - x0) * (y1 - y0))))
    mask_box = mask_bbox(mask)
    bbox_vs_box = box_iou(mask_box, box) if (mask_box is not None and box is not None) else None
    low, high = box_area_range
    if state in (CLEAN, PARTIAL, OCCLUDED) and ioa is not None and not (low <= ioa <= high):
        # advisory only: the state stays a geometric fact, the ratio is reported for triage
        reason = reason or f"area_vs_box_out_of_range({ioa:.2f})"
    return {
        "state": state,
        "reason": reason,
        "area_px": area,
        "area_ratio": round(area_ratio, 6),
        "box_ioa": round(ioa, 4) if ioa is not None else None,
        "mask_box_iou": round(bbox_vs_box, 4) if bbox_vs_box is not None else None,
        "holes_ratio": round(_holes_ratio(mask), 4),
        "border_px": _border_pixels(mask),
        "mask_bbox": [round(v, 2) for v in mask_box] if mask_box else None,
    }


def temporal_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float | None:
    """IoU of two masks resized to a common 256-long-side grid (different images, same object)."""
    if mask_a is None or mask_b is None:
        return None
    fa = foreground(mask_a).astype(np.uint8)
    fb = foreground(mask_b).astype(np.uint8)
    if fa.sum() == 0 or fb.sum() == 0:
        return None
    target = (256, 256)
    a = cv2.resize(fa, target, interpolation=cv2.INTER_NEAREST)
    b = cv2.resize(fb, target, interpolation=cv2.INTER_NEAREST)
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return round(inter / union, 4) if union else None
