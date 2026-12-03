"""Unit tests: ReconstructionInput <-> COLMAP text model (ADR-005 F7)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from synthetic import make_input, make_scene

from obj3d.reconstruction.backends.photogrammetry.model_io import (
    camera_params_from_intrinsics,
    import_sparse_model,
    quaternion_to_rotation,
    rotation_to_quaternion,
    write_model,
)
from obj3d.reconstruction.base import Intrinsics, ReconstructionError


def _parse_images(path: Path) -> dict[str, dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out: dict[str, dict] = {}
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        name = tokens[9]
        points = lines[index].split()
        index += 1
        out[name] = {
            "image_id": int(tokens[0]),
            "q": tuple(float(v) for v in tokens[1:5]),
            "t": np.array([float(v) for v in tokens[5:8]]),
            "camera_id": int(tokens[8]),
            "points2d": [
                (float(points[3 * k]), float(points[3 * k + 1]), int(points[3 * k + 2]))
                for k in range(len(points) // 3)
            ],
        }
    return out


def _parse_points(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        track = [
            (int(tokens[8 + 2 * k]), int(tokens[9 + 2 * k]))
            for k in range((len(tokens) - 8) // 2)
        ]
        out[int(tokens[0])] = {
            "xyz": np.array([float(v) for v in tokens[1:4]]),
            "track": track,
        }
    return out


def _camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t


def test_camera_and_image_roundtrip(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3)
    inp = make_input(scene, tmp_path / "work")
    files = write_model(inp, tmp_path / "out")
    images = _parse_images(files.images_txt)
    assert set(images) == set(scene.image_names)
    for view in scene.views:
        row = images[view.image_name]
        R2 = quaternion_to_rotation(row["q"])
        assert np.allclose(R2, view.R_wc, atol=1e-9)
        assert np.allclose(row["t"], view.t_wc, atol=1e-9)
        assert np.allclose(_camera_center(R2, row["t"]), view.camera_center, atol=1e-9)
        assert row["camera_id"] == view.camera_id

    camera_lines = [
        line for line in files.cameras_txt.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(camera_lines) == 1
    tokens = camera_lines[0].split()
    assert tokens[0] == "1"
    assert tokens[1] == "PINHOLE"
    assert int(tokens[2]) == scene.width
    assert int(tokens[3]) == scene.height
    assert float(tokens[4]) == pytest.approx(scene.focal)


def test_transposed_rotation_is_not_symmetric(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3)
    inp = make_input(scene, tmp_path / "work")
    transposed = dataclasses.replace(
        inp,
        views=tuple(
            dataclasses.replace(view, R_wc=np.asarray(view.R_wc).T) for view in inp.views
        ),
    )
    files = write_model(transposed, tmp_path / "out")
    images = _parse_images(files.images_txt)
    checked = 0
    for view in inp.views:
        if np.allclose(view.R_wc, np.asarray(view.R_wc).T):
            # A symmetric R makes R and R^T the same rotation; this view cannot
            # distinguish the two conventions. Other views must.
            continue
        row = images[view.image_name]
        R2 = quaternion_to_rotation(row["q"])
        wrong_center = _camera_center(R2, row["t"])
        right_center = view.camera_center
        assert np.linalg.norm(wrong_center - right_center) > 0.05, (
            "a transposed R_wc must not reproduce the same camera centre; the test would "
            "pass by symmetry otherwise"
        )
        checked += 1
    assert checked >= 1, "fixture must contain a non-symmetric rotation"


def test_points3d_tracks_reference_real_2d_points(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3)
    inp = make_input(scene, tmp_path / "work")
    imported = import_sparse_model(scene.model_dir, scene.image_names)
    assert len(imported.points) >= 10
    files = write_model(inp, tmp_path / "out", points=imported.points)
    images = _parse_images(files.images_txt)
    points = _parse_points(files.points3d_txt)
    assert len(points) == files.points_written
    for point_id, point in points.items():
        assert len(point["track"]) >= 2
        for image_id, point2d_idx in point["track"]:
            image = next(row for row in images.values() if row["image_id"] == image_id)
            assert 0 <= point2d_idx < len(image["points2d"])
            assert image["points2d"][point2d_idx][2] == point_id, (
                f"point {point_id} track points at 2D index {point2d_idx}, which belongs "
                f"to point {image['points2d'][point2d_idx][2]}"
            )
    # every 2D observation must be finite
    for image in images.values():
        for u, v, _ in image["points2d"]:
            assert math.isfinite(u) and math.isfinite(v)


def test_simple_radial_params_are_preserved(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3)
    camera_id = next(iter(scene.cameras))
    intr = scene.cameras[camera_id]
    radial = Intrinsics(
        camera_id=camera_id,
        model="SIMPLE_RADIAL",
        width=intr.width,
        height=intr.height,
        params=(intr.fx, intr.cx, intr.cy, -0.08),
        K=intr.K,
        distortion=(-0.08,),
    )
    model, params = camera_params_from_intrinsics(radial)
    assert model == "SIMPLE_RADIAL"
    assert params == pytest.approx((intr.fx, intr.cx, intr.cy, -0.08))


def test_bad_parameter_count_is_rejected(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=2)
    inp = make_input(scene, tmp_path / "work")
    camera_id = next(iter(scene.cameras))
    bad = Intrinsics(
        camera_id=camera_id,
        model="PINHOLE",
        width=scene.width,
        height=scene.height,
        params=(1.0, 2.0, 3.0),
        K=scene.cameras[camera_id].K,
    )
    bad_input = dataclasses.replace(inp, cameras={camera_id: bad})
    with pytest.raises(ReconstructionError, match="needs 4 parameters"):
        write_model(bad_input, tmp_path / "bad")


def test_duplicate_image_names_are_rejected(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3)
    inp = make_input(scene, tmp_path / "work")
    views = list(inp.views)
    views[1] = dataclasses.replace(views[1], image_name=views[0].image_name)
    duplicate = dataclasses.replace(inp, views=tuple(views))
    with pytest.raises(ReconstructionError, match="duplicate image_name"):
        write_model(duplicate, tmp_path / "dup")


def test_quaternion_roundtrip_random_rotations() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.standard_normal(4)
        q /= np.linalg.norm(q)
        R = quaternion_to_rotation(q)
        q2 = rotation_to_quaternion(R)
        assert np.allclose(quaternion_to_rotation(q2), R, atol=1e-9)


def test_rotation_rejects_non_rotation() -> None:
    with pytest.raises(ReconstructionError):
        rotation_to_quaternion(np.diag([1.0, 1.0, 2.0]))
