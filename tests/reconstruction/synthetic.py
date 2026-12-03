"""Synthetic, deterministic 3-view/5-view pinhole scenes for backend tests.

Nothing here is a substitute for a real reconstruction; it is a controlled
fixture with known geometry, masks and a COLMAP text model so the backend's
camera conversion, mask remap and dense command chain can be exercised offline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from obj3d.reconstruction.base import (
    DatasetMetadata,
    ExtrinsicConvention,
    Intrinsics,
    MaskState,
    ReconstructionInput,
    ScaleStatus,
    View,
)


@dataclass(frozen=True)
class SyntheticScene:
    root: Path
    width: int
    height: int
    focal: float
    image_names: tuple[str, ...]
    model_dir: Path
    cameras: dict[int, Intrinsics]
    views: tuple[View, ...]
    scene_radius: float


def _look_at(center: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    up = np.array([0.0, 1.0, 0.0])
    z = target - center
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R_wc = np.stack([x, y, z], axis=0)
    return R_wc, -R_wc @ center


def _ray_box(origin: np.ndarray, direction: np.ndarray, half: float = 1.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / direction
        t0 = (-half - origin) * inv
        t1 = (half - origin) * inv
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)
    near = np.max(tmin, axis=-1)
    far = np.min(tmax, axis=-1)
    hit = far >= np.maximum(near, 0.0)
    t = np.where(near > 0, near, far)
    return hit, t


def _texture(px, py, pz, nx, ny, nz) -> np.ndarray:
    u = np.where(np.abs(nx) > 0.9, py, px)
    v = np.where(np.abs(nx) > 0.9, pz, np.where(np.abs(ny) > 0.9, pz, py))
    checker = (np.floor((u + 1) * 8).astype(int) + np.floor((v + 1) * 8).astype(int)) % 2
    return np.stack(
        [50 + 180 * checker, 70 + 120 * (1 - checker), 200 - 130 * checker], axis=-1
    ).astype(np.uint8)


def _render(width: int, height: int, focal: float, R_wc: np.ndarray, t_wc: np.ndarray):
    yy, xx = np.mgrid[0:height, 0:width]
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    pixels = np.stack([xx + 0.5, yy + 0.5, np.ones_like(xx, dtype=np.float64)], axis=-1)
    direction_cam = pixels @ np.linalg.inv(K).T
    direction_world = direction_cam @ R_wc
    direction_world /= np.linalg.norm(direction_world, axis=-1, keepdims=True)
    centre = -R_wc.T @ t_wc
    hit, distance = _ray_box(centre, direction_world)
    points = centre + direction_world * distance[..., None]
    normals = np.zeros_like(points)
    axis = np.argmax(np.abs(points), axis=-1)
    for k in range(3):
        mask = axis == k
        normals[mask, k] = np.sign(points[mask, k])
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[hit] = _texture(
        points[..., 0][hit], points[..., 1][hit], points[..., 2][hit],
        normals[..., 0][hit], normals[..., 1][hit], normals[..., 2][hit],
    )
    return rgb, (hit.astype(np.uint8) * 255)


def _rotation_to_quaternion(R: np.ndarray) -> tuple[float, float, float, float]:
    trace = float(np.trace(R))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    return w, x, y, z


def make_scene(
    root: Path,
    *,
    views: int = 5,
    width: int = 320,
    height: int = 240,
    focal: float = 350.0,
    with_points: bool = True,
) -> SyntheticScene:
    """Render a textured cube and write a COLMAP text model next to it."""
    root = Path(root)
    if root.exists():
        import shutil

        shutil.rmtree(root)
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    (root / "model").mkdir()

    camera_id = 1
    pose_list = []
    azimuths = np.linspace(-50.0, 50.0, views)
    for index, azimuth in enumerate(azimuths):
        a = math.radians(float(azimuth))
        e = math.radians(12.0)
        centre = np.array(
            [5.0 * math.cos(e) * math.sin(a), 5.0 * math.sin(e), 5.0 * math.cos(e) * math.cos(a)]
        )
        R_wc, t_wc = _look_at(centre, np.zeros(3))
        name = f"{index + 1:06d}.jpg"
        rgb, mask = _render(width, height, focal, R_wc, t_wc)
        Image.fromarray(rgb).save(root / "images" / name, quality=95)
        Image.fromarray(mask, mode="L").save(root / "masks" / f"{name}.png")
        pose_list.append((index + 1, name, R_wc, t_wc))

    # Cube surface points with 2D tracks; used by the backend as the supplied
    # SfM model, and as the independent reference for seed-point tests.
    cube_points = []
    for axis in range(3):
        for sign in (-1, 1):
            for a in np.linspace(-0.75, 0.75, 4):
                for b in np.linspace(-0.75, 0.75, 4):
                    xyz = np.zeros(3)
                    xyz[axis] = sign
                    xyz[(axis + 1) % 3] = a
                    xyz[(axis + 2) % 3] = b
                    normal = np.zeros(3)
                    normal[axis] = sign
                    cube_points.append((xyz, normal))
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    observations = [[] for _ in pose_list]
    points3d = []
    for xyz, normal in cube_points:
        track = []
        for view_index, (_, _, R_wc, t_wc) in enumerate(pose_list):
            centre = -R_wc.T @ t_wc
            if np.dot(normal, centre - xyz) <= 0.05:
                continue
            xc = R_wc @ xyz + t_wc
            if xc[2] <= 0:
                continue
            uv = K @ (xc / xc[2])
            if not (2 <= uv[0] < width - 2 and 2 <= uv[1] < height - 2):
                continue
            direction = xyz - centre
            distance = np.linalg.norm(direction)
            direction /= distance
            hit, t = _ray_box(centre, direction[None, :])
            if not hit[0] or abs(t[0] - distance) > 1e-3:
                continue
            track.append((view_index, float(uv[0]), float(uv[1])))
        if len(track) >= 2:
            point_index = len(points3d)
            points3d.append((xyz, track))
            for view_index, u, v in track:
                observations[view_index].append((u, v, point_index + 1))

    with (root / "model" / "cameras.txt").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Camera list\n")
        handle.write(f"{camera_id} PINHOLE {width} {height} {focal:.9g} {focal:.9g} "
                     f"{width / 2:.9g} {height / 2:.9g}\n")
    with (root / "model" / "images.txt").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Image list\n")
        for view_index, (image_id, name, R_wc, t_wc) in enumerate(pose_list):
            qw, qx, qy, qz = _rotation_to_quaternion(R_wc)
            handle.write(
                f"{image_id} {qw:.12g} {qx:.12g} {qy:.12g} {qz:.12g} "
                f"{t_wc[0]:.12g} {t_wc[1]:.12g} {t_wc[2]:.12g} {camera_id} {name}\n"
            )
            handle.write(
                " ".join(f"{u:.6f} {v:.6f} {pid}" for u, v, pid in observations[view_index]) + "\n"
            )
    with (root / "model" / "points3D.txt").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# 3D point list\n")
        for point_index, (xyz, track) in enumerate(points3d):
            entries = []
            for view_index, _u, _v in track:
                point2d_index = next(
                    idx
                    for idx, (_, _, pid) in enumerate(observations[view_index])
                    if pid == point_index + 1
                )
                entries.append(f"{pose_list[view_index][0]} {point2d_index}")
            handle.write(
                f"{point_index + 1} {xyz[0]:.9g} {xyz[1]:.9g} {xyz[2]:.9g} "
                f"128 128 128 0.0 " + " ".join(entries) + "\n"
            )

    K_full = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    intrinsics = Intrinsics(
        camera_id=camera_id,
        model="PINHOLE",
        width=width,
        height=height,
        params=(focal, focal, width / 2, height / 2),
        K=K_full,
    )
    views_out = tuple(
        View(
            view_id=view_index,
            image_id=image_id,
            camera_id=camera_id,
            image_name=name,
            image_path=(root / "images" / name).resolve(),
            mask_path=(root / "masks" / f"{name}.png").resolve(),
            width=width,
            height=height,
            R_wc=R_wc,
            t_wc=t_wc,
            mask_area_ratio=0.3,
            mask_state=MaskState.CLEAN,
        )
        for view_index, (image_id, name, R_wc, t_wc) in enumerate(pose_list)
    )
    return SyntheticScene(
        root=root,
        width=width,
        height=height,
        focal=focal,
        image_names=tuple(name for _, name, _, _ in pose_list),
        model_dir=root / "model",
        cameras={camera_id: intrinsics},
        views=views_out,
        scene_radius=1.0,
    )


def make_input(
    scene: SyntheticScene,
    work_dir: Path,
    *,
    config: dict | None = None,
    sparse_model_dir: Path | None = None,
) -> ReconstructionInput:
    dataset = DatasetMetadata(
        dataset_name="synthetic_cube",
        scene_dir=scene.root,
        manifest_path=scene.root / "manifest.json",
        index_path=scene.root / "index.json",
        camera_report_path=scene.root / "report.json",
        notes=("synthetic fixture; known cube geometry",),
    )
    return ReconstructionInput(
        dataset=dataset,
        image_dir=scene.root / "images",
        mask_dir=scene.root / "masks",
        views=scene.views,
        cameras=scene.cameras,
        extrinsic_convention=ExtrinsicConvention.WORLD_TO_CAM,
        scale=ScaleStatus.UNSCALED,
        metres_per_unit=1.0,
        work_dir=Path(work_dir),
        config=config or {},
        sparse_model_dir=Path(sparse_model_dir) if sparse_model_dir is not None else None,
    )
