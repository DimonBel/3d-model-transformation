"""``metadata.json`` and ``evaluation.json`` builders (ARCHITECTURE.md §2.2).

Honesty rules encoded here: unknown values are ``null`` rather than invented; ``isolation`` is
``null`` unless isolation actually ran; every non-ground-truth metric is labelled a proxy in
``evaluation.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..profiling.stats import utc_now

SCHEMA_VERSION = 1


def build_metadata(
    *,
    dataset: str | None,
    target: Mapping[str, Any] | None,
    method: Mapping[str, Any],
    units: Mapping[str, Any],
    up: Mapping[str, Any],
    geometry: Mapping[str, Any],
    texture: Mapping[str, Any],
    bounds: Mapping[str, Any],
    cameras: Mapping[str, Any] | None,
    source_images: Sequence[Mapping[str, Any]],
    isolation: Mapping[str, Any] | None,
    versions: Mapping[str, str],
    warnings: Sequence[str],
    mesh: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "dataset": dataset,
        "target": dict(target) if target else None,
        "method": dict(method),
        "units": dict(units),
        "up": dict(up),
        "geometry": dict(geometry),
        "mesh": dict(mesh) if mesh else None,
        "texture": dict(texture),
        "bounds": dict(bounds),
        "cameras": dict(cameras) if cameras else None,
        "source_images": [dict(row) for row in source_images],
        "isolation": dict(isolation) if isolation else None,
        "versions": dict(versions),
        "warnings": list(warnings),
    }


def mesh_bounds(mesh) -> dict[str, list[float]]:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    if not np.isfinite(bounds).all():  # pragma: no cover - guarded by load_mesh
        bounds = np.zeros((2, 3))
    centre = bounds.mean(axis=0)
    size = bounds[1] - bounds[0]
    return {
        "min": [round(float(v), 6) for v in bounds[0]],
        "max": [round(float(v), 6) for v in bounds[1]],
        "centre": [round(float(v), 6) for v in centre],
        "size": [round(float(v), 6) for v in size],
    }


def build_evaluation(
    *,
    geometry: Mapping[str, Any],
    texture: Mapping[str, Any],
    cameras: Mapping[str, Any] | None,
    performance: Mapping[str, Any],
    ground_truth: bool = False,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "ground_truth": bool(ground_truth),
        "proxy_metrics_do_not_prove_geometric_accuracy": True,
        "object_isolation": {
            "background_contamination_proxy": None,
            "mask_iou_vs_render_proxy": None,
            "component_count": geometry.get("components"),
            "note": "isolation has not run; component_count describes the exported mesh only"
            if not geometry.get("after_isolation")
            else None,
        },
        "cameras": {
            "registered_fraction": (cameras or {}).get("registered_fraction"),
            "mean_reprojection_error_px": (cameras or {}).get("mean_reproj_err_px"),
        },
        "geometry": {
            "completeness_proxy": None,
            "accuracy_proxy": None,
            "normal_consistency": None,
            "chamfer_distance": None,
            "vertices": geometry.get("vertices"),
            "faces": geometry.get("faces"),
            "is_watertight": geometry.get("is_watertight"),
        },
        "rendering": {
            "psnr": None,
            "ssim": None,
            "texture_coverage": texture.get("coverage"),
            "texture_coverage_is_proxy": True,
            "texture_coverage_detail": texture.get("coverage_detail"),
        },
        "performance": dict(performance),
        "notes": list(notes),
    }


def file_size(path: Path) -> int | None:
    try:
        return int(Path(path).stat().st_size)
    except OSError:  # pragma: no cover
        return None
