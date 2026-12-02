"""Up-axis estimation (ADR-004, review F10).

The world frame inherited from SfM has an arbitrary orientation, so a fixed -90 deg X rotation is
wrong by construction. Instead we look for the dominant surface direction in the geometry (the
ground plane, or the base of the object) and rotate to +Y only when that estimate is confident.

This is deliberately a *heuristic*: ``up_confidence`` is the area fraction of the dominant normal
cluster, and the sign is chosen so the bulk of the geometry lies above the plane (an object rests
on its base). A failed estimate is reported, never papered over.
"""

from __future__ import annotations

import numpy as np
import trimesh


def _face_normals_weighted(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=1)
    good = (lengths > 1e-12) & np.isfinite(areas) & (areas > 0)
    return normals[good] / lengths[good, None], areas[good]


def estimate_up(
    mesh: trimesh.Trimesh,
    *,
    normal_tolerance_deg: float = 10.0,
    min_inlier_ratio: float = 0.15,
    max_candidates: int = 4000,
    seed: int = 0,
) -> dict[str, object]:
    """Return ``{world_up, up_confidence, method, inlier_ratio, sigma_deg}``.

    Method: area-weighted RANSAC over face normals. A candidate direction scores the total area
    of faces whose normal is within ``normal_tolerance_deg`` of it (either sign). The sign is
    then chosen so most of the geometry is above the plane that supports the cluster.
    """
    normals, areas = _face_normals_weighted(mesh)
    out: dict[str, object] = {
        "world_up": [0.0, 1.0, 0.0],
        "up_confidence": 0.0,
        "up_axis_estimated": False,
        "method": "dominant_normal",
        "inlier_ratio": 0.0,
        "faces": int(len(normals)),
    }
    if len(normals) < 12:
        out["reason"] = "too_few_faces"
        return out

    total_area = float(areas.sum())
    if total_area <= 0:  # pragma: no cover - guarded above
        out["reason"] = "zero_area"
        return out

    rng = np.random.default_rng(seed)
    if len(normals) > max_candidates:
        picks = rng.choice(len(normals), size=max_candidates, replace=False, p=areas / total_area)
    else:
        picks = np.arange(len(normals))
    cos_tol = float(np.cos(np.deg2rad(normal_tolerance_deg)))

    best_direction = None
    best_score = -1.0
    # Deterministic: iterate candidates in a fixed order (area-weighted sample without replacement
    # would be random; sorted by area first keeps it reproducible for the same mesh).
    candidate_order = picks[np.argsort(-areas[picks], kind="stable")]
    for index in candidate_order:
        direction = normals[index]
        dots = np.abs(normals @ direction)
        score = float(areas[dots >= cos_tol].sum())
        if score > best_score:
            best_score, best_direction = score, direction
    if best_direction is None:  # pragma: no cover - defensive
        out["reason"] = "no_candidate"
        return out

    direction = np.asarray(best_direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    dots = np.abs(normals @ direction)
    inlier = dots >= cos_tol
    inlier_ratio = float(areas[inlier].sum() / total_area)
    out["inlier_ratio"] = round(inlier_ratio, 4)

    # Sign: the ground/base normal points from the supporting plane into the object, so the bulk
    # of the vertices must sit on the +direction side of the plane through the minimum.
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    projections = vertices @ direction
    spread = float(projections.max() - projections.min())
    if spread <= 0:  # pragma: no cover
        out["reason"] = "degenerate"
        return out
    low_side = float((projections < projections.min() + 0.05 * spread).mean())
    high_side = float((projections > projections.max() - 0.05 * spread).mean())
    # If more geometry hugs the maximum, flip so it hugs the minimum (the base).
    if high_side > low_side:
        direction = -direction

    out["world_up"] = [round(float(v), 6) for v in direction]
    out["up_confidence"] = round(inlier_ratio, 4)
    out["up_axis_estimated"] = bool(inlier_ratio >= min_inlier_ratio)
    out["sigma_deg"] = round(float(np.degrees(np.arccos(min(1.0, float(np.mean(dots[inlier])))))), 3) if inlier.any() else None
    if not out["up_axis_estimated"]:
        out["reason"] = f"inlier_ratio {inlier_ratio:.3f} < min_inlier_ratio {min_inlier_ratio:.3f}"
    return out
