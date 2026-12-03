"""Visibility test (F4): is this face the nearest surface in a view, or is it behind something?

A projection vote alone keeps anything that *lands* inside the mask — including the wall two metres
behind the statue. This module builds a **rasterised depth grid** per view: every triangle is
rasterised into a reduced-resolution grid and the nearest camera-space depth is kept per pixel. A
face is visible in a view only when the depth at its centroid (3x3-neighbourhood minimum, to absorb
pixel-boundary aliasing) is within ``depth_tolerance_rel`` of the face's own depth.

The rasteriser is vectorised over triangles (bounding-box candidates, screen-space barycentric
coordinates, perspective-correct 1/z interpolation) and chunked so memory stays bounded on large
Poisson meshes. It is a *sampled-resolution* test — resolution is recorded everywhere it is
reported — but its coverage is exact at the pixel level, so a face cannot "see itself" through gaps
the way a sparse splat can.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .support import ViewFrame, project


@dataclass(slots=True)
class Visibility:
    votes: np.ndarray                     # per-face count of views where it is the nearest surface
    checked: np.ndarray                   # per-face count of views where it was inside the frame
    views: int = 0
    resolution: int = 480
    method: str = "zbuffer_raster"
    depth_tolerance_rel: float = 0.02
    skipped: list[dict[str, Any]] = field(default_factory=list)


def _grid_shape(frame: ViewFrame, resolution: int) -> tuple[int, int]:
    scale = resolution / float(max(frame.width, frame.height))
    return max(8, int(round(frame.height * scale))), max(8, int(round(frame.width * scale)))


def _nearest_per_pixel(keys: np.ndarray, depths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((depths, keys))
    keys_sorted = keys[order]
    depths_sorted = depths[order]
    first = np.ones(len(keys_sorted), dtype=bool)
    first[1:] = keys_sorted[1:] != keys_sorted[:-1]
    return keys_sorted[first], depths_sorted[first]


def _rasterise_chunk(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    depth_v: np.ndarray,
    faces: np.ndarray,
    *,
    width: int,
    height: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise one face chunk; return (pixel keys, perspective-correct depth) per covered pixel."""
    f = faces
    x0, y0, x1, y1, x2, y2 = (
        grid_x[f[:, 0]], grid_y[f[:, 0]],
        grid_x[f[:, 1]], grid_y[f[:, 1]],
        grid_x[f[:, 2]], grid_y[f[:, 2]],
    )
    min_x = np.floor(np.minimum.reduce([x0, x1, x2])).astype(np.int64)
    max_x = np.ceil(np.maximum.reduce([x0, x1, x2])).astype(np.int64)
    min_y = np.floor(np.minimum.reduce([y0, y1, y2])).astype(np.int64)
    max_y = np.ceil(np.maximum.reduce([y0, y1, y2])).astype(np.int64)
    # fully outside the grid before clipping (clipping would hide this)
    outside = (max_x < 0) | (min_x > width - 1) | (max_y < 0) | (min_y > height - 1)
    min_x = np.clip(min_x, 0, width - 1)
    max_x = np.clip(max_x, 0, width - 1)
    min_y = np.clip(min_y, 0, height - 1)
    max_y = np.clip(max_y, 0, height - 1)
    bw = max_x - min_x + 1
    bh = max_y - min_y + 1
    counts = bw * bh
    if outside.any():
        keep = ~outside
        f = f[keep]
        x0, y0, x1, y1, x2, y2 = x0[keep], y0[keep], x1[keep], y1[keep], x2[keep], y2[keep]
        min_x, min_y, bw, bh, counts = min_x[keep], min_y[keep], bw[keep], bh[keep], counts[keep]
    if len(f) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    total = int(counts.sum())
    face_index = np.repeat(np.arange(len(f)), counts)
    offsets = np.arange(total, dtype=np.int64) - np.repeat(
        np.cumsum(counts) - counts, counts
    ).astype(np.int64)
    px = min_x[face_index] + (offsets % bw[face_index])
    py = min_y[face_index] + (offsets // bw[face_index])

    ax0, ay0 = x0[face_index], y0[face_index]
    ax1, ay1 = x1[face_index], y1[face_index]
    ax2, ay2 = x2[face_index], y2[face_index]
    denominator = (ay1 - ay2) * (ax0 - ax2) + (ax2 - ax1) * (ay0 - ay2)
    valid_den = np.abs(denominator) > 1e-12
    denominator = np.where(valid_den, denominator, 1.0)
    w0 = ((ay1 - ay2) * (px - ax2) + (ax2 - ax1) * (py - ay2)) / denominator
    w1 = ((ay2 - ay0) * (px - ax2) + (ax0 - ax2) * (py - ay2)) / denominator
    w2 = 1.0 - w0 - w1
    inside = valid_den & (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
    if not inside.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    face_index = face_index[inside]
    px, py, w0, w1, w2 = px[inside], py[inside], w0[inside], w1[inside], w2[inside]
    z0, z1, z2 = depth_v[f[:, 0]][face_index], depth_v[f[:, 1]][face_index], depth_v[f[:, 2]][face_index]
    inv_z = w0 / z0 + w1 / z1 + w2 / z2
    with np.errstate(divide="ignore"):
        z = 1.0 / inv_z
    good = np.isfinite(z) & (z > 0)
    keys = (py[good] * width + px[good]).astype(np.int64)
    return keys, z[good]


def rasterise_depth(
    frame: ViewFrame,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    resolution: int = 480,
    chunk_faces: int = 8192,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Nearest camera-space depth per grid pixel (``inf`` where nothing was rasterised)."""
    height, width = _grid_shape(frame, resolution)
    uv, depth = project(vertices, frame)
    scale_x = width / float(frame.width)
    scale_y = height / float(frame.height)
    grid_x = uv[:, 0] * scale_x
    grid_y = uv[:, 1] * scale_y
    valid = (depth > 1e-9) & np.isfinite(depth)
    tri_ok = valid[faces].all(axis=1)
    usable = faces[tri_ok]
    info: dict[str, Any] = {
        "grid": [int(width), int(height)],
        "faces": int(len(usable)),
        "faces_skipped": int((~tri_ok).sum()),
    }
    if len(usable) == 0:
        return np.full((height, width), np.inf, dtype=np.float64), info

    keys_parts: list[np.ndarray] = []
    depth_parts: list[np.ndarray] = []
    for start in range(0, len(usable), chunk_faces):
        chunk = usable[start : start + chunk_faces]
        keys, depths = _rasterise_chunk(
            grid_x, grid_y, depth, chunk, width=width, height=height
        )
        if len(keys) == 0:
            continue
        keys, depths = _nearest_per_pixel(keys, depths)
        keys_parts.append(keys)
        depth_parts.append(depths)

    grid = np.full((height, width), np.inf, dtype=np.float64)
    if keys_parts:
        keys = np.concatenate(keys_parts)
        depths = np.concatenate(depth_parts)
        keys, depths = _nearest_per_pixel(keys, depths)
        grid.reshape(-1)[keys] = depths
    info["covered_pixels"] = int(np.isfinite(grid).sum())
    return grid, info


def _neighbourhood_min(grid: np.ndarray, radius: int = 1) -> np.ndarray:
    height, width = grid.shape
    padded = np.full((height + 2 * radius, width + 2 * radius), np.inf, dtype=np.float64)
    padded[radius : radius + height, radius : radius + width] = grid
    result = padded[radius : radius + height, radius : radius + width].copy()
    for dy in range(0, 2 * radius + 1):
        for dx in range(0, 2 * radius + 1):
            if dy == radius and dx == radius:
                continue
            result = np.minimum(
                result, padded[dy : dy + height, dx : dx + width]
            )
    return result


def zbuffer_visibility(
    vertices: np.ndarray,
    centroids: np.ndarray,
    faces: np.ndarray,
    frames: list[ViewFrame],
    *,
    resolution: int = 480,
    depth_tolerance_rel: float = 0.02,
    min_views: int = 1,
) -> Visibility:
    """Per-face visibility votes against a rasterised depth grid in every frame."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    centroids = np.asarray(centroids, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    n_faces = len(centroids)
    votes = np.zeros(n_faces, dtype=np.int32)
    checked = np.zeros(n_faces, dtype=np.int32)
    skipped: list[dict[str, Any]] = []
    used = 0

    for frame in frames:
        height, width = _grid_shape(frame, resolution)
        grid, info = rasterise_depth(frame, vertices, faces, resolution=resolution)
        uv_faces, depth_faces = project(centroids, frame)
        valid_faces = (depth_faces > 1e-9) & (
            (uv_faces[:, 0] >= 0)
            & (uv_faces[:, 0] <= frame.width - 1)
            & (uv_faces[:, 1] >= 0)
            & (uv_faces[:, 1] <= frame.height - 1)
        )
        checked += valid_faces.astype(np.int32)
        if not valid_faces.any():
            skipped.append({"image_name": frame.image_name, "reason": "no face centroid in frame"})
            continue
        if info.get("covered_pixels", 0) == 0:
            skipped.append(
                {"image_name": frame.image_name, "reason": "no triangle rasterised in frame"}
            )
            continue

        nearest_grid = _neighbourhood_min(grid, radius=1)
        gx = np.clip(
            np.round(uv_faces[valid_faces, 0] * width / frame.width).astype(np.int64), 0, width - 1
        )
        gy = np.clip(
            np.round(uv_faces[valid_faces, 1] * height / frame.height).astype(np.int64),
            0,
            height - 1,
        )
        nearest = nearest_grid[gy, gx]
        zf = depth_faces[valid_faces]
        tolerance = depth_tolerance_rel * np.maximum(zf, 1e-9)
        visible = np.isfinite(nearest) & (zf - nearest <= tolerance)
        votes[valid_faces] += visible.astype(np.int32)
        used += 1

    if used == 0:
        skipped.append({"image_name": "*", "reason": "no frame produced a usable z-buffer"})
    return Visibility(
        votes=votes,
        checked=checked,
        views=used,
        resolution=int(resolution),
        depth_tolerance_rel=float(depth_tolerance_rel),
        skipped=skipped,
    )


def keep_mask(visibility: Visibility, *, min_views: int = 1) -> np.ndarray:
    return visibility.votes >= int(min_views)
