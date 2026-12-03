"""Mask-seeded sparse points: the no-SfM-points fallback.

COLMAP's dense stage uses the sparse model twice:

* ``patch_match_stereo`` with ``__auto__`` selects source images by *shared 3D
  tracks*, and computes per-image depth ranges from track depths;
* ``stereo_fusion`` selects overlapping images by shared tracks.

The preferred source is ``ReconstructionInput.sparse_model_dir`` (COLMAP model
from the cameras stage). It is optional: when ``None`` the input carries only
cameras and poses (no 3D points). In that case every fused point would be an
independent single-view sample and PatchMatch would have no source images. This
module derives a small, honest seed cloud from the silhouettes: for pairs of views
it triangulates rays
through sampled mask positions. Those points are used only for depth ranges and
image-overlap bookkeeping, never exported as the reconstruction result. Each
seed point carries the views whose masks contain its projection, so the COLMAP
model is valid (tracks reference real 2D observations).

This is a heuristic. The preferred source remains the developer's SfM model
(``sparse.source: auto|config|camera_report``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from obj3d.reconstruction.base import ReconstructionError, ReconstructionInput

from .masks import read_mask
from .model_io import Observation, SparsePoint


@dataclass(slots=True)
class SeedResult:
    points: list[SparsePoint]
    source: str
    depth_ranges: dict[int, tuple[float, float]]
    global_depth_range: tuple[float, float] | None
    centre: tuple[float, float, float] | None
    warnings: list[str] = field(default_factory=list)


def _pixel_ray(intr, R_wc: np.ndarray, t_wc: np.ndarray, u: float, v: float):
    """Camera centre and world-space unit ray through pixel (u, v)."""
    K = np.array(
        [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    d_cam = np.linalg.solve(K, np.array([u, v, 1.0], dtype=np.float64))
    d_cam /= np.linalg.norm(d_cam)
    d_world = R_wc.T @ d_cam
    d_world /= np.linalg.norm(d_world)
    centre = -R_wc.T @ np.asarray(t_wc, dtype=np.float64)
    return centre, d_world


def _triangulate(p1, d1, p2, d2) -> tuple[np.ndarray, float, float, float]:
    """Closest midpoint of two rays; returns (X, s, t, angle_deg)."""
    cross = float(np.dot(d1, d2))
    denom = 1.0 - cross * cross
    if denom < 1e-8:
        raise ValueError("parallel rays")
    diff = p2 - p1
    d = float(np.dot(d1, diff))
    e = float(np.dot(d2, diff))
    s = (d - cross * e) / denom
    t = (cross * d - e) / denom
    x1 = p1 + s * d1
    x2 = p2 + t * d2
    angle = math.degrees(math.acos(max(-1.0, min(1.0, abs(cross)))))
    return (x1 + x2) * 0.5, s, t, angle


def _mask_grid_points(mask: np.ndarray, grid: int) -> list[tuple[float, float]]:
    """``grid x grid`` positions inside the mask bounding box, snapped onto white."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ReconstructionError("mask is empty; cannot seed cameras")
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    height, width = mask.shape
    max_radius = max(4.0, 0.05 * min(width, height))
    out: list[tuple[float, float]] = []
    for gy in range(grid):
        for gx in range(grid):
            u = x0 + (gx + 0.5) / grid * max(1.0, x1 - x0)
            v = y0 + (gy + 0.5) / grid * max(1.0, y1 - y0)
            out.append(_snap_inside(mask, u, v, max_radius))
    return out


def _snap_inside(
    mask: np.ndarray, u: float, v: float, max_radius: float
) -> tuple[float, float]:
    width, height = mask.shape[1], mask.shape[0]
    xi = int(round(u))
    yi = int(round(v))
    if 0 <= xi < width and 0 <= yi < height and mask[yi, xi] > 127:
        return float(u), float(v)
    radius = int(math.ceil(max_radius))
    for r in range(1, radius + 1):
        # spiral-ish search: box ring of radius r
        for dy in range(-r, r + 1):
            for dx in (-r, r) if abs(dy) != r else range(-r, r + 1):
                x, y = xi + dx, yi + dy
                if 0 <= x < width and 0 <= y < height and mask[y, x] > 127:
                    return float(x), float(y)
    # last resort: mask centroid
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def _project(intr, R_wc: np.ndarray, t_wc: np.ndarray, X: np.ndarray) -> tuple[float, float, float]:
    xc = R_wc @ X + t_wc
    depth = float(xc[2])
    if depth <= 1e-9:
        return float("nan"), float("nan"), depth
    u = intr.fx * xc[0] / xc[2] + intr.cx
    v = intr.fy * xc[1] / xc[2] + intr.cy
    return float(u), float(v), depth


def seed_from_masks(
    inp: ReconstructionInput,
    *,
    grid: int = 3,
    min_angle_deg: float = 1.0,
    max_angle_deg: float = 75.0,
    min_baseline_ratio: float = 0.02,
    depth_margin: Sequence[float] = (0.5, 1.8),
    masks: Mapping[int, np.ndarray] | None = None,
) -> SeedResult:
    """Triangulate mask rays over view pairs into a seed cloud."""
    if len(inp.views) < 2:
        raise ReconstructionError("mask seeding needs at least two views")
    mask_by_view: dict[int, np.ndarray] = {}
    for view in inp.views:
        mask = masks.get(view.view_id) if masks else None
        if mask is None:
            mask = read_mask(view.mask_path, expected=(view.width, view.height))
        if mask.shape != (view.height, view.width):
            raise ReconstructionError(
                f"view {view.view_id}: mask shape {mask.shape} != {(view.height, view.width)}"
            )
        mask_by_view[view.view_id] = mask

    ray_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    grid_points: dict[int, list[tuple[float, float]]] = {}
    for view in inp.views:
        intr = inp.intrinsics_of(view)
        points = _mask_grid_points(mask_by_view[view.view_id], max(1, grid))
        grid_points[view.view_id] = points
        for idx, (u, v) in enumerate(points):
            ray_cache[(view.view_id, idx, 0)] = _pixel_ray(intr, view.R_wc, view.t_wc, u, v)

    centres = {view.view_id: view.camera_center for view in inp.views}
    pair_distances = [
        float(np.linalg.norm(centres[a] - centres[b]))
        for i, a in enumerate(centres)
        for b in list(centres)[i + 1 :]
    ]
    scene_scale = float(np.median(pair_distances)) if pair_distances else 1.0
    dedupe_voxel = max(scene_scale * 0.01, 1e-9)
    seen: dict[tuple[int, int, int], SparsePoint] = {}
    points: list[SparsePoint] = []
    warnings: list[str] = []

    def add_point(X: np.ndarray, pair: tuple[int, int]) -> None:
        if not np.all(np.isfinite(X)):
            return
        key = tuple(int(round(c / dedupe_voxel)) for c in X)
        if key in seen:
            existing = seen[key]
            names = {obs.image_name for obs in existing.observations}
            extra = tuple(
                obs for obs in _visible_observations(inp, X, mask_by_view) if obs.image_name not in names
            )
            if extra:
                merged = SparsePoint(
                    point_id=existing.point_id,
                    xyz=existing.xyz,
                    r=existing.r,
                    g=existing.g,
                    b=existing.b,
                    error=existing.error,
                    observations=existing.observations + extra,
                )
                seen[key] = merged
                points[points.index(existing)] = merged
            return
        observations = _visible_observations(inp, X, mask_by_view)
        if len(observations) < 2:
            return
        point = SparsePoint(
            point_id=len(points) + 1,
            xyz=(float(X[0]), float(X[1]), float(X[2])),
            observations=tuple(observations),
        )
        seen[key] = point
        points.append(point)

    for i, a in enumerate(inp.views):
        for b in inp.views[i + 1 :]:
            baseline = float(np.linalg.norm(centres[a.view_id] - centres[b.view_id]))
            if baseline <= 1e-9:
                continue
            for idx in range(len(grid_points[a.view_id])):
                p1, d1 = ray_cache[(a.view_id, idx, 0)]
                p2, d2 = ray_cache[(b.view_id, idx, 0)]
                try:
                    X, s, t, angle = _triangulate(p1, d1, p2, d2)
                except ValueError:
                    continue
                if s <= 0.0 or t <= 0.0:
                    continue
                if not (min_angle_deg <= angle <= max_angle_deg):
                    continue
                if baseline / max(s, t) < min_baseline_ratio:
                    continue
                add_point(X, (a.view_id, b.view_id))

    if not points:
        warnings.append("pairwise mask triangulation produced no points; trying all-ray intersection")
        X = _intersect_all_rays(inp, ray_cache, grid_points)
        if X is not None:
            add_point(X, (0, 0))
    if not points:
        raise ReconstructionError(
            "could not derive any seed 3D point from masks and cameras; supply a sparse "
            "COLMAP model (sparse.source: config / camera_report) or check that the masks "
            "overlap and the poses are in the same frame"
        )

    # per-view depth ranges
    depth_ranges: dict[int, tuple[float, float]] = {}
    all_depths: list[float] = []
    for view in inp.views:
        depths = []
        for point in points:
            if any(obs.image_name == view.image_name for obs in point.observations):
                X = np.asarray(point.xyz, dtype=np.float64)
                depths.append(float(np.dot(view.R_wc[2], X) + view.t_wc[2]))
        depths = [d for d in depths if d > 0.0]
        if depths:
            depth_ranges[view.view_id] = (min(depths), max(depths))
            all_depths.extend(depths)

    global_range: tuple[float, float] | None = None
    if all_depths:
        median = float(np.median(all_depths))
        lo, hi = float(depth_margin[0]), float(depth_margin[1])
        global_range = (max(median * lo, 1e-6), max(median * hi, median * lo * 1.01))
    centre = np.mean([p.xyz for p in points], axis=0) if points else None
    if len(points) < 5:
        warnings.append(
            f"only {len(points)} seed points; depth ranges and fusion overlap are coarse"
        )
    return SeedResult(
        points=points,
        source="mask_centroid_triangulation",
        depth_ranges=depth_ranges,
        global_depth_range=global_range,
        centre=tuple(float(c) for c in centre) if centre is not None else None,
        warnings=warnings,
    )


def _visible_observations(
    inp: ReconstructionInput,
    X: np.ndarray,
    masks: Mapping[int, np.ndarray],
) -> list[Observation]:
    observations: list[Observation] = []
    for view in inp.views:
        intr = inp.intrinsics_of(view)
        u, v, depth = _project(intr, view.R_wc, view.t_wc, X)
        if depth <= 0.0 or not (math.isfinite(u) and math.isfinite(v)):
            continue
        xi, yi = int(round(u)), int(round(v))
        if not (0 <= xi < view.width and 0 <= yi < view.height):
            continue
        if masks[view.view_id][yi, xi] <= 127:
            continue
        observations.append(Observation(view.image_name, u, v))
    return observations


def _intersect_all_rays(
    inp: ReconstructionInput,
    ray_cache: Mapping[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
    grid_points: Mapping[int, Sequence[tuple[float, float]]],
) -> np.ndarray | None:
    """Least-squares point closest to all centroid rays."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    used = 0
    for view in inp.views:
        idx = len(grid_points[view.view_id]) // 2  # centre cell
        centre, direction = ray_cache[(view.view_id, idx, 0)]
        projector = np.eye(3) - np.outer(direction, direction)
        A += projector
        b += projector @ centre
        used += 1
    if used < 2:
        return None
    try:
        X = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    # Keep only if the point is in front of at least one camera.
    if not any(float(np.dot(view.R_wc[2], X) + view.t_wc[2]) > 0.0 for view in inp.views):
        return None
    return X
