"""Data-driven world up axis (ADR-004, F10).

Two independent estimates, cross-checked:

* **plane** — the normal of the dominant ground plane, oriented towards the object;
* **cameras** — the consensus of the camera up vectors. COLMAP uses OpenCV axes (+y down), so each
  camera's world-up is ``-R_wc[1, :]``; if the photos were taken roughly level, those agree.

The result is a *confidence*, never an assumption: agreeing sources give the mean of the two with
confidence ≈ their agreement; a single source is penalised; disagreement keeps the camera estimate
(gravity is more reliable from many cameras than from one plane) and says so.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .support import ViewFrame


def camera_up(frames: list[ViewFrame]) -> dict[str, Any]:
    """Consensus world-up from the registered cameras."""
    if not frames:
        return {"world_up": None, "agreement": 0.0, "cameras": 0}
    ups = np.asarray([-np.asarray(frame.R, dtype=np.float64)[1, :] for frame in frames])
    norms = np.linalg.norm(ups, axis=1)
    keep = norms > 1e-9
    if not keep.any():  # pragma: no cover - degenerate poses
        return {"world_up": None, "agreement": 0.0, "cameras": 0}
    ups = ups[keep] / norms[keep, None]
    mean = ups.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm < 1e-9:  # cameras point every way round: no consensus
        return {"world_up": None, "agreement": 0.0, "cameras": int(len(ups))}
    mean = mean / norm
    agreement = float(np.mean(np.abs(ups @ mean)))
    return {"world_up": mean, "agreement": round(agreement, 4), "cameras": int(len(ups))}


def estimate_up(
    *,
    frames: list[ViewFrame],
    plane_normal: np.ndarray | None,
    plane_support: float,
    agreement_min: float = 0.8,
    max_angle_deg: float = 20.0,
    plane_support_for_full_confidence: float = 0.3,
) -> dict[str, Any]:
    """Combine plane and camera evidence into ``{world_up, up_confidence, up_axis_estimated}``."""
    cameras = camera_up(frames)
    camera_vector = cameras["world_up"]
    camera_confidence = float(cameras["agreement"]) if camera_vector is not None else 0.0
    if camera_vector is not None and camera_confidence < agreement_min:
        # no consensus: the cameras were not held level, so do not trust their up
        camera_confidence *= 0.5

    plane_vector = None
    plane_confidence = 0.0
    if plane_normal is not None:
        normal = np.asarray(plane_normal, dtype=np.float64)
        norm = float(np.linalg.norm(normal))
        if norm > 1e-9:
            plane_vector = normal / norm
            plane_confidence = float(
                min(1.0, plane_support / max(1e-9, plane_support_for_full_confidence))
            )

    result: dict[str, Any] = {
        "world_up": [0.0, 1.0, 0.0],
        "up_confidence": 0.0,
        "up_axis_estimated": False,
        "camera_up": None if camera_vector is None else [round(float(v), 6) for v in camera_vector],
        "camera_agreement": round(camera_confidence, 4),
        "plane_up": None if plane_vector is None else [round(float(v), 6) for v in plane_vector],
        "plane_support": round(float(plane_support), 4),
        "cameras": cameras["cameras"],
        "method": "plane_x_camera_consensus",
    }

    if plane_vector is not None and camera_vector is not None:
        cosine = float(plane_vector @ camera_vector)
        result["agreement_cos"] = round(cosine, 4)
        if cosine >= np.cos(np.radians(max_angle_deg)):
            blended = plane_vector + camera_vector
            blended = blended / max(1e-9, float(np.linalg.norm(blended)))
            result["world_up"] = [round(float(v), 6) for v in blended]
            result["up_confidence"] = round(0.5 * (plane_confidence + camera_confidence), 4)
            result["sources"] = "plane+cameras"
        else:
            # the plane and the cameras disagree: trust gravity (cameras), record the conflict
            result["world_up"] = [round(float(v), 6) for v in camera_vector]
            result["up_confidence"] = round(0.5 * camera_confidence, 4)
            result["sources"] = "cameras"
            result["sources_disagree"] = True
            result["reason"] = "plane normal and camera-up consensus disagree"
    elif camera_vector is not None:
        result["world_up"] = [round(float(v), 6) for v in camera_vector]
        result["up_confidence"] = round(0.8 * camera_confidence, 4)
        result["sources"] = "cameras"
    elif plane_vector is not None:
        result["world_up"] = [round(float(v), 6) for v in plane_vector]
        result["up_confidence"] = round(0.6 * plane_confidence, 4)
        result["sources"] = "plane"
    else:
        result["sources"] = "none"
        result["reason"] = "no plane and no camera consensus"

    result["up_axis_estimated"] = bool(result["up_confidence"] > 0.0)
    return result
