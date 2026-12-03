"""Box geometry: original-pixel contract, rescaling, NMS, selection parsing (ARCHITECTURE §2.4).

One rule matters more than the rest: **detector output never leaves this module in detector
pixels**. ``rescale_boxes`` is the only place the input scale factor exists, and every box written
to ``candidates.json`` has been through it and through ``clip_box``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..errors import UsageError


def box_area(box: list[float] | tuple[float, ...]) -> float:
    x0, y0, x1, y1 = box
    return max(0.0, float(x1) - float(x0)) * max(0.0, float(y1) - float(y0))


def box_iou(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = box_area(a) + box_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def clip_box(box: list[float], width: int, height: int) -> list[float]:
    x0 = min(max(float(box[0]), 0.0), float(width))
    y0 = min(max(float(box[1]), 0.0), float(height))
    x1 = min(max(float(box[2]), 0.0), float(width))
    y1 = min(max(float(box[3]), 0.0), float(height))
    return [x0, y0, x1, y1]


def validate_box(box, width: int, height: int, *, clip: bool = False) -> list[float]:
    """Original-pixel box, valid for an image of ``width`` x ``height``.

    ``clip=False`` rejects anything outside the image (used by ``--select`` so a typo fails
    loudly); ``clip=True`` clamps detector output that overshoots by a pixel.
    """
    try:
        values = [float(v) for v in box]
    except (TypeError, ValueError) as exc:
        raise UsageError(f"box must be four numbers [x0,y0,x1,y1], got {box!r}") from exc
    if len(values) != 4:
        raise UsageError(f"box must have 4 values [x0,y0,x1,y1], got {len(values)}")
    x0, y0, x1, y1 = values
    if not (x1 > x0 and y1 > y0):
        raise UsageError(f"box must satisfy x1>x0 and y1>y0, got {values}")
    if clip:
        values = clip_box(values, width, height)
        x0, y0, x1, y1 = values
    if not (0.0 <= x0 < x1 <= width and 0.0 <= y0 < y1 <= height):
        raise UsageError(
            f"box {[round(v, 1) for v in values]} is outside the {width}x{height} image"
        )
    return values


def rescale_boxes(
    boxes: list[list[float]], src_size: tuple[int, int], dst_size: tuple[int, int]
) -> list[list[float]]:
    """Map boxes from detector input pixels to original pixels.

    ``src_size``/``dst_size`` are ``(width, height)``. This is the only scale conversion in the
    pipeline; callers must pass the size they actually fed the model.
    """
    sw, sh = float(src_size[0]), float(src_size[1])
    dw, dh = float(dst_size[0]), float(dst_size[1])
    if sw <= 0 or sh <= 0:
        raise ValueError("src_size must be positive")
    sx, sy = dw / sw, dh / sh
    return [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]


def nms(boxes: list[dict], iou_threshold: float) -> list[dict]:
    """Greedy non-maximum suppression, deterministic (score desc, then input order)."""
    order = sorted(range(len(boxes)), key=lambda i: (-float(boxes[i].get("score", 0.0)), i))
    kept: list[dict] = []
    for index in order:
        candidate = boxes[index]
        if all(box_iou(candidate["box"], k["box"]) <= iou_threshold for k in kept):
            kept.append(candidate)
    return kept


def parse_select_image(value: str) -> tuple[str, list[float]]:
    """Parse ``image.jpg:x0,y0,x1,y1`` (also ``image.jpg: x0 y0 x1 y1``)."""
    if ":" not in value:
        raise UsageError(
            "--select image.jpg:x0,y0,x1,y1 expected (e.g. --select IMG_0001.jpg:812,340,1460,1010)"
        )
    image, coords = value.rsplit(":", 1)
    parts = [p for p in coords.replace(",", " ").split() if p]
    if len(parts) != 4:
        raise UsageError(f"--select box needs 4 numbers, got {coords!r}")
    return image.strip(), [float(p) for p in parts]


def find_image(index, name: str) -> str:
    """Resolve a user-supplied image reference (basename or relative path) to ``index.image_name``."""
    name = Path(name).name
    if index.by_name(name) is not None:
        return name
    matches = [v.image_name for v in index.views if v.image_path.endswith(name)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise UsageError(f"image '{name}' is not in index.json")
    raise UsageError(f"image reference '{name}' matches several views: {matches[:3]}")


def boxes_to_mask(box: list[float], width: int, height: int) -> np.ndarray:
    """A uint8 255/0 mask of exactly the box (fallback segmenter / tests)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    mask[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)] = 255
    return mask
