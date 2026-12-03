"""``cameras/report.json`` — registration health, honestly reported (ARCHITECTURE.md §2 row 6)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from ..profiling.stats import utc_now


def component_stats(reconstruction) -> dict[str, Any]:
    """Connected components of the image graph (images linked when they share a 3D point)."""
    images = list(reconstruction.images.values())
    parent = {image.image_id: image.image_id for image in images}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_point: dict[int, list[int]] = {}
    for image in images:
        for point2d in image.points2D:
            if point2d.has_point3D():
                by_point.setdefault(int(point2d.point3D_id), []).append(int(image.image_id))
    for image_ids in by_point.values():
        first = image_ids[0]
        for other in image_ids[1:]:
            union(first, other)

    sizes = Counter(find(image.image_id) for image in images)
    return {
        "count": len(sizes),
        "sizes": sorted(sizes.values(), reverse=True),
        "largest": max(sizes.values()) if sizes else 0,
    }


def build_report(
    *,
    reconstruction,
    camera_payload: dict[str, Any],
    unregistered: list[dict[str, Any]],
    processed_names: list[str],
    timings: dict[str, float],
    applied: dict[str, Any],
    params: dict[str, Any],
    warnings: list[str],
    run_id: str | None,
    data_root: str,
) -> dict[str, Any]:
    rows = camera_payload["views"]
    errors = [row["mean_reproj_err_px"] for row in rows if row["mean_reproj_err_px"] is not None]
    n_input = len(processed_names)
    n_registered = len(rows)
    per_camera = Counter(row["camera_id"] for row in rows)
    try:
        global_error = float(reconstruction.compute_mean_reprojection_error())
    except Exception:  # pragma: no cover - defensive
        global_error = float(np.mean(errors)) if errors else None
    try:
        mean_track = float(reconstruction.compute_mean_track_length())
    except Exception:  # pragma: no cover
        mean_track = None

    return {
        "schema_version": 1,
        "created_at": utc_now(),
        "run_id": run_id,
        "data_root": data_root,
        "source": camera_payload["source"],
        "counts": {
            "n_input": n_input,
            "n_registered": n_registered,
            "n_unregistered": n_input - n_registered,
            "registered_fraction": round(n_registered / n_input, 4) if n_input else 0.0,
            "cameras": len(per_camera),
            "points3d": int(len(reconstruction.points3D)),
            "images_per_camera": dict(sorted(per_camera.items())),
        },
        "reprojection": {
            "mean_reproj_err_px": round(global_error, 4) if global_error is not None else None,
            "mean_of_image_means_px": round(float(np.mean(errors)), 4) if errors else None,
            "median_of_image_means_px": round(float(np.median(errors)), 4) if errors else None,
            "p95_of_image_means_px": round(float(np.percentile(errors, 95)), 4) if errors else None,
            "definition": "distance between observed keypoints and reprojected 3D points (px)",
        },
        "structure": {
            "components": component_stats(reconstruction),
            "mean_track_length": round(mean_track, 4) if mean_track is not None else None,
            "mean_observations_per_image": round(
                float(reconstruction.compute_mean_observations_per_reg_image()), 2
            )
            if hasattr(reconstruction, "compute_mean_observations_per_reg_image")
            else None,
        },
        "timings_s": timings,
        "params": params,
        "applied_colmap_options": applied,
        "unregistered": unregistered,
        "warnings": warnings,
    }
