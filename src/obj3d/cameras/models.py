"""``cameras/camera_models.json`` — the frozen camera artefact (ARCHITECTURE.md §3.3, F7).

COLMAP stores ``cam_from_world`` (world → camera), which is exactly the contract's convention:
``X_cam = R_wc @ X_world + t_wc``. This module never transposes it, and it records the intrinsics
rescaling when COLMAP worked on a resized image.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..errors import StageError
from ..profiling.stats import utc_now


def _matrix(value) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3, 3):
        raise StageError(f"expected a 3x3 rotation, got shape {array.shape}")
    return array


def scale_intrinsics(K: np.ndarray, from_size: tuple[int, int], to_size: tuple[int, int]) -> tuple[np.ndarray, list[float]]:
    """Rescale a calibration matrix from ``from_size`` to ``to_size`` (both ``(w, h)``)."""
    fw, fh = float(from_size[0]), float(from_size[1])
    tw, th = float(to_size[0]), float(to_size[1])
    if fw <= 0 or fh <= 0:
        raise StageError("camera has a non-positive image size")
    if (int(fw), int(fh)) == (int(tw), int(th)):
        return K.copy(), [1.0, 1.0]
    sx, sy = tw / fw, th / fh
    scaled = K.copy()
    scaled[0, 0] *= sx
    scaled[1, 1] *= sy
    scaled[0, 2] *= sx
    scaled[1, 2] *= sy
    return scaled, [round(sx, 6), round(sy, 6)]


def distortion_of(camera) -> list[float]:
    """Distortion parameters in COLMAP order (everything not focal/principal point).

    ``extra_params_idxs`` is a method in pycolmap 4.2 (a field in some other builds), so it is
    called defensively — silently returning ``[]`` here would drop real distortion terms.
    """
    params = np.asarray(camera.params, dtype=np.float64).ravel()
    idxs: list[int] = []
    try:
        extra = camera.extra_params_idxs
        idxs = list(extra() if callable(extra) else extra)
    except Exception:  # pragma: no cover - very old bindings
        idxs = []
    return [round(float(params[i]), 8) for i in idxs]


def colmap_params(model: str, K: np.ndarray, distortion: list[float]) -> tuple[float, ...]:
    """Rebuild the COLMAP parameter tuple for ``model`` from K + distortion.

    Only the models we actually emit are covered; anything else returns ``()`` and the backend
    must rely on ``K``/``distortion`` (which are always present and unambiguous).
    """
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    d = [float(v) for v in distortion]
    name = (model or "").upper()
    if name == "PINHOLE":
        return (fx, fy, cx, cy)
    if name == "SIMPLE_PINHOLE":
        return (fx, cx, cy)
    if name == "SIMPLE_RADIAL":
        return (fx, cx, cy, *(d[:1] or [0.0]))
    if name == "RADIAL":
        return (fx, cx, cy, *(d[:2] if len(d) >= 2 else [0.0, 0.0]))
    if name == "OPENCV":
        return (fx, fy, cx, cy, *(d[:4] if len(d) >= 4 else [0.0] * 4))
    if name == "OPENCV_FISHEYE":
        return (fx, fy, cx, cy, *(d[:4] if len(d) >= 4 else [0.0] * 4))
    return ()


def _rotation_of(image) -> np.ndarray:
    """``image.cam_from_world`` is a method in pycolmap 4.2 (a field in some other builds)."""
    rigid = image.cam_from_world
    if callable(rigid):
        rigid = rigid()
    return _matrix(rigid.rotation.matrix())


def _translation_of(image) -> np.ndarray:
    rigid = image.cam_from_world
    if callable(rigid):
        rigid = rigid()
    return np.asarray(rigid.translation, dtype=np.float64)


def per_image_reprojection_error(reconstruction, image) -> float | None:
    """Mean reprojection error of the image's registered 2D observations, in pixels."""
    errors: list[float] = []
    camera = reconstruction.cameras[image.camera_id]
    rotation = _rotation_of(image)
    translation = _translation_of(image)
    for point2d in image.points2D:
        if not point2d.has_point3D():
            continue
        point3d = reconstruction.points3D[point2d.point3D_id]
        xyz_cam = rotation @ np.asarray(point3d.xyz, dtype=np.float64) + translation
        if xyz_cam[2] <= 1e-9:
            continue
        try:
            uv = np.asarray(camera.img_from_cam(xyz_cam.reshape(1, 3)), dtype=np.float64).ravel()
        except Exception:  # pragma: no cover - camera without distortion support
            continue
        errors.append(float(np.linalg.norm(uv - np.asarray(point2d.xy, dtype=np.float64))))
    return round(float(np.mean(errors)), 4) if errors else None


def build_camera_models(
    *,
    reconstruction,
    index,
    processed_names: list[str],
    colmap_version: str | None,
    colmap_sha256: str | None,
    sparse_rel: str,
    run_id: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return ``(payload, unregistered)`` for ``camera_models.json``."""
    images_by_name = {image.name: image for image in reconstruction.images.values()}
    views: list[dict[str, Any]] = []
    unregistered: list[dict[str, Any]] = []

    for name in processed_names:
        view = index.by_name(name)
        if view is None:  # pragma: no cover - index/COLMAP mismatch
            continue
        image = images_by_name.get(name)
        if image is None:
            unregistered.append(
                {"image_name": name, "view_id": view.view_id, "reason": "no_match"}
            )
            continue
        camera = reconstruction.cameras[image.camera_id]
        K = np.asarray(camera.calibration_matrix(), dtype=np.float64)
        K, scale = scale_intrinsics(K, (int(camera.width), int(camera.height)), (view.width, view.height))
        rotation = _rotation_of(image)
        translation = _translation_of(image)
        views.append(
            {
                "view_id": view.view_id,
                "image_id": int(image.image_id),
                "camera_id": int(camera.camera_id),
                "image_name": name,
                "width": int(view.width),
                "height": int(view.height),
                "model": str(camera.model_name),
                "K": [[round(float(v), 10) for v in row] for row in K],
                "distortion": distortion_of(camera),
                "R_wc": [[round(float(v), 12) for v in row] for row in rotation],
                "t_wc": [round(float(v), 10) for v in translation],
                "registered": True,
                "mean_reproj_err_px": per_image_reprojection_error(reconstruction, image),
                "num_points3d": int(image.num_points3D),
                "k_scale": scale,
            }
        )

    payload = {
        "schema_version": 1,
        "source": {
            "tool": "colmap",
            "version": colmap_version,
            "model": sparse_rel,
            "format": "bin",
            "bindings": "pycolmap",
        },
        "extrinsic_convention": "world_to_cam",
        "pixel_convention": "corner_origin_centres_at_plus_half",
        "intrinsics_space": "original_pixels",
        "created_at": utc_now(),
        "run_id": run_id,
        "activity_source": "datasets/viewset.json",
        "activity_note": (
            "per-view activity is intentionally not stored here; it changes after identity-recheck "
            "and repair segmentation, so consumers must read datasets/viewset.json"
        ),
        "colmap_sha256": colmap_sha256,
        "counts": {
            "views": len(views) + len(unregistered),
            "registered": len(views),
            "unregistered": len(unregistered),
            "cameras": len(reconstruction.cameras),
            "points3d": int(len(reconstruction.points3D)),
        },
        "views": views,
        "unregistered": unregistered,
    }
    return payload, unregistered
