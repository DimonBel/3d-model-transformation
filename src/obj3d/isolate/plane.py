"""Dominant-plane removal (stage 9): the ground/pedestal the object stands on.

RANSAC on the surviving vertices. A plane is removed only when all of these hold, so a plane that
cuts *through* the object can never delete it:

1. support: at least ``min_support`` of the sampled vertices lie within the thickness;
2. orientation: the normal is within ``max_angle_to_up_deg`` of the estimated world up (a ground
   plane is horizontal by definition);
3. budget: the faces it would delete are at most ``max_removed_fraction`` of the supported faces.

Everything is recorded (normal, offset, inliers, removed faces) so a reviewer can see what happened.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class Plane:
    normal: np.ndarray | None
    offset: float
    inliers: np.ndarray
    support: float
    thickness: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "normal": None if self.normal is None else [round(float(v), 6) for v in self.normal],
            "offset": round(float(self.offset), 6),
            "support": round(float(self.support), 4),
            "thickness": round(float(self.thickness), 6),
            "inliers": int(self.inliers.sum()),
        }


def ransac_plane(
    points: np.ndarray,
    *,
    iterations: int = 500,
    thickness_rel: float = 0.01,
    seed: int = 0,
    max_points: int = 60_000,
) -> Plane:
    """Best plane through ``points`` (deterministic: fixed RNG seed, fixed sampling)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    empty = Plane(None, 0.0, np.zeros(len(points), dtype=bool), 0.0, 0.0)
    if len(points) < 4:  # three points and a little redundancy; an 8-vertex box is enough
        return empty

    rng = np.random.default_rng(seed)
    if len(points) > max_points:
        sample_idx = rng.choice(len(points), size=max_points, replace=False)
        sample = points[sample_idx]
    else:
        sample = points
    diagonal = float(np.linalg.norm(sample.max(axis=0) - sample.min(axis=0)))
    thickness = max(1e-9, thickness_rel * diagonal)

    best_count = -1
    best_normal = None
    best_offset = 0.0
    for _ in range(int(iterations)):
        idx = rng.choice(len(sample), size=3, replace=False)
        p0, p1, p2 = sample[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            continue
        normal = normal / norm
        offset = -float(normal @ p0)
        count = int((np.abs(sample @ normal + offset) <= thickness).sum())
        if count > best_count:
            best_count, best_normal, best_offset = count, normal, offset
    if best_normal is None:  # pragma: no cover - degenerate input
        return empty

    inliers = np.abs(points @ best_normal + best_offset) <= thickness
    support = float(inliers.sum()) / float(len(points))
    return Plane(best_normal, best_offset, inliers, support, thickness)


def orient_towards(normal: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Flip ``normal`` so it points towards ``reference`` (the object side of the plane)."""
    return normal if float(normal @ reference) >= 0 else -normal


def faces_on_plane(
    vertices: np.ndarray, faces: np.ndarray, plane: Plane, *, thickness: float | None = None
) -> np.ndarray:
    """Faces whose three vertices all lie within ``thickness`` of the plane."""
    if plane.normal is None:
        return np.zeros(len(faces), dtype=bool)
    t = plane.thickness if thickness is None else float(thickness)
    distances = np.abs(np.asarray(vertices, dtype=np.float64) @ plane.normal + plane.offset)
    near_vertex = distances <= t
    return near_vertex[faces].all(axis=1)


def decide_removal(
    *,
    plane: Plane,
    up: np.ndarray | None,
    faces_to_remove: np.ndarray,
    supported_faces: int,
    min_support: float,
    max_angle_to_up_deg: float,
    max_removed_fraction: float,
) -> dict[str, Any]:
    """Apply the three guards; return a decision with its reason (never a silent removal)."""
    removed = int(faces_to_remove.sum())
    fraction = removed / float(max(1, supported_faces))
    decision: dict[str, Any] = {
        "plane": plane.as_dict(),
        "candidate_faces": removed,
        "candidate_fraction": round(fraction, 4),
        "removed": False,
        "reason": None,
    }
    if plane.normal is None:
        decision["reason"] = "no_plane"
        return decision
    if plane.support < min_support:
        decision["reason"] = f"support {plane.support:.3f} < min_support {min_support}"
        return decision
    if up is not None:
        cosine = abs(float(plane.normal @ np.asarray(up, dtype=np.float64)))
        decision["angle_to_up_deg"] = round(float(np.degrees(np.arccos(min(1.0, cosine)))), 3)
        if cosine < np.cos(np.radians(max_angle_to_up_deg)):
            decision["reason"] = (
                f"plane normal is {decision['angle_to_up_deg']} deg from up "
                f"(max {max_angle_to_up_deg}); not a ground plane"
            )
            return decision
    if fraction > max_removed_fraction:
        decision["reason"] = (
            f"would remove {fraction:.1%} of supported faces (> {max_removed_fraction:.0%}); "
            "plane probably cuts through the object"
        )
        return decision
    decision["removed"] = True
    return decision
