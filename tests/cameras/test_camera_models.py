"""COLMAP -> camera_models.json -> ReconstructionInput contract (ARCHITECTURE §3.3, F7).

The "COLMAP" side is a faithful stand-in for pycolmap's objects (same attribute names, same
world-to-camera convention), so these tests exercise our translation layer exactly — including the
one failure mode that symmetry hides: a transposed `R_wc` still yields a valid rotation matrix, so
the check must be the **camera centre**, not orthonormality.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from obj3d.cameras.models import build_camera_models, scale_intrinsics
from obj3d.cameras.report import build_report, component_stats
from obj3d.cameras.stage import load_camera_models
from obj3d.errors import StageError
from obj3d.io.index import Index
from obj3d.reconstruction.base import (
    DatasetMetadata,
    ExtrinsicConvention,
    Intrinsics,
    ReconstructionInput,
    ScaleStatus,
    View,
)


# -- pycolmap-shaped fakes -----------------------------------------------------------------------


class _Rotation:
    def __init__(self, matrix: np.ndarray) -> None:
        self._matrix = np.asarray(matrix, dtype=np.float64)

    def matrix(self) -> np.ndarray:
        return self._matrix


class _Rigid3d:
    def __init__(self, rotation: np.ndarray, translation: np.ndarray) -> None:
        self.rotation = _Rotation(rotation)
        self.translation = np.asarray(translation, dtype=np.float64)


class _Point2D:
    def __init__(self, xy, point3d_id: int = -1) -> None:
        self.xy = np.asarray(xy, dtype=np.float64)
        self.point3D_id = int(point3d_id)

    def has_point3D(self) -> bool:
        return self.point3D_id >= 0


class _Point3D:
    def __init__(self, xyz) -> None:
        self.xyz = np.asarray(xyz, dtype=np.float64)


class _Camera:
    def __init__(self, *, camera_id=1, width=1920, height=1080, fx=1500.0, fy=1500.0, cx=960.0, cy=540.0,
                 model_name="OPENCV", params=None, extra_params_idxs=(4, 5, 6, 7)) -> None:
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.model_name = model_name
        self._fx, self._fy, self._cx, self._cy = fx, fy, cx, cy
        self.params = list(params) if params is not None else [fx, fy, cx, cy, -0.08, 0.01, 0.001, -0.002]
        self.extra_params_idxs = list(extra_params_idxs)

    def calibration_matrix(self) -> np.ndarray:
        return np.array([[self._fx, 0.0, self._cx], [0.0, self._fy, self._cy], [0.0, 0.0, 1.0]])

    def img_from_cam(self, xyz) -> np.ndarray:
        points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        u = self._fx * points[:, 0] / points[:, 2] + self._cx
        v = self._fy * points[:, 1] / points[:, 2] + self._cy
        return np.stack([u, v], axis=1)


class _Image:
    def __init__(self, *, image_id: int, name: str, camera_id: int, R: np.ndarray, t: np.ndarray,
                 points2D=None) -> None:
        self.image_id = image_id
        self.name = name
        self.camera_id = camera_id
        self.cam_from_world = _Rigid3d(R, t)
        self.points2D = list(points2D or [])
        self.num_points3D = sum(1 for p in self.points2D if p.has_point3D())


class _Reconstruction:
    def __init__(self, cameras: dict, images: dict, points3D: dict) -> None:
        self.cameras = cameras
        self.images = images
        self.points3D = points3D

    def num_reg_images(self) -> int:
        return len(self.images)

    def compute_mean_reprojection_error(self) -> float:
        return 0.5

    def compute_mean_track_length(self) -> float:
        return 3.0

    def compute_mean_observations_per_reg_image(self) -> float:
        return float(sum(image.num_points3D for image in self.images.values()) / max(1, len(self.images)))


def _index(names_and_sizes) -> Index:
    return Index.build(
        "scene",
        [(name, name, width, height, "sha-" + name, None) for name, width, height in names_and_sizes],
    )


def _recon_two_views() -> tuple[_Reconstruction, Index]:
    camera = _Camera()
    # camera 1 at the origin looking down +Z; camera 2 rotated 20 deg about Y, 1 m along -X.
    # A non-identity rotation matters: with R == I a transposed read would be undetectable.
    angle = np.deg2rad(20.0)
    R2 = np.array(
        [[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]]
    )
    point = np.array([0.0, 0.0, 5.0])
    images = {
        1: _Image(image_id=1, name="a.jpg", camera_id=1, R=np.eye(3), t=np.zeros(3),
                  points2D=[_Point2D([camera._cx, camera._cy], 1)]),
        2: _Image(image_id=2, name="b.jpg", camera_id=1, R=R2, t=np.array([-1.0, 0.0, 0.0]),
                  points2D=[_Point2D([camera._cx, camera._cy], 1)]),
    }
    recon = _Reconstruction({1: camera}, images, {1: _Point3D(point)})
    index = _index([("a.jpg", 1920, 1080), ("b.jpg", 1920, 1080)])
    return recon, index


# -- tests --------------------------------------------------------------------------------------


def test_camera_models_preserve_world_to_camera() -> None:
    recon, index = _recon_two_views()
    payload, unregistered = build_camera_models(
        reconstruction=recon, index=index, processed_names=["a.jpg", "b.jpg"],
        colmap_version="4.2.1", colmap_sha256="deadbeef", sparse_rel="cameras/sparse/0", run_id="r1",
    )
    assert unregistered == []
    rows = {row["image_name"]: row for row in payload["views"]}
    assert set(rows) == {"a.jpg", "b.jpg"}

    row = rows["a.jpg"]
    R = np.asarray(row["R_wc"])
    t = np.asarray(row["t_wc"])
    K = np.asarray(row["K"])
    assert np.allclose(R, np.eye(3))
    assert np.allclose(t, np.zeros(3))
    assert K.shape == (3, 3)
    assert K[0, 0] == pytest.approx(1500.0)
    assert row["width"] == 1920 and row["height"] == 1080
    assert row["registered"] is True
    assert payload["extrinsic_convention"] == "world_to_cam"
    assert payload["intrinsics_space"] == "original_pixels"
    assert payload["source"]["version"] == "4.2.1"

    # the centre convention is the one the contract states: C_world = -R_wc^T t_wc
    centre_a = -R.T @ t
    R_b = np.asarray(rows["b.jpg"]["R_wc"])
    t_b = np.asarray(rows["b.jpg"]["t_wc"])
    centre_b = -R_b.T @ t_b
    assert np.allclose(centre_a, [0, 0, 0])
    assert np.isclose(np.linalg.norm(centre_b), 1.0)  # the translation is 1 m
    assert not np.allclose(centre_b, [-1.0, 0.0, 0.0])  # rotated basis, not the raw t


def test_camera_models_do_not_export_stale_active_flags() -> None:
    """Activity changes after the cameras stage; storing a snapshot here is a consumer trap."""
    recon, index = _recon_two_views()
    payload, _ = build_camera_models(
        reconstruction=recon, index=index, processed_names=["a.jpg", "b.jpg"],
        colmap_version="4.2.1", colmap_sha256="x", sparse_rel="s", run_id=None,
    )
    assert payload["activity_source"] == "datasets/viewset.json"
    assert "activity_note" in payload
    assert all("active" not in row for row in payload["views"])


def test_camera_models_json_feeds_reconstruction_input(tmp_path: Path) -> None:
    """The whole point of §3.3: the JSON must be enough to build a ReconstructionInput."""
    recon, index = _recon_two_views()
    payload, _ = build_camera_models(
        reconstruction=recon, index=index, processed_names=["a.jpg", "b.jpg"],
        colmap_version="4.2.1", colmap_sha256="x", sparse_rel="cameras/sparse/0", run_id=None,
    )
    path = tmp_path / "camera_models.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_camera_models(path)

    views = []
    cameras: dict[int, Intrinsics] = {}
    for row in loaded["views"]:
        K = np.asarray(row["K"], dtype=np.float64)
        cameras[int(row["camera_id"])] = Intrinsics(
            camera_id=int(row["camera_id"]), model=row["model"], width=row["width"],
            height=row["height"], params=tuple(row["distortion"]), K=K,
            distortion=tuple(row["distortion"]),
        )
        views.append(
            View(
                view_id=int(row["view_id"]), image_id=int(row["image_id"]),
                camera_id=int(row["camera_id"]), image_name=row["image_name"],
                image_path=Path(row["image_name"]), mask_path=Path("m.png"),
                width=int(row["width"]), height=int(row["height"]),
                R_wc=np.asarray(row["R_wc"], dtype=np.float64),
                t_wc=np.asarray(row["t_wc"], dtype=np.float64),
                mask_area_ratio=0.2,
            )
        )
    metadata = DatasetMetadata(
        dataset_name="d", scene_dir=tmp_path, manifest_path=tmp_path / "m.json",
        index_path=tmp_path / "i.json", camera_report_path=tmp_path / "r.json",
    )
    inp = ReconstructionInput(
        dataset=metadata, image_dir=tmp_path, mask_dir=tmp_path, views=tuple(views),
        cameras=cameras, extrinsic_convention=ExtrinsicConvention.WORLD_TO_CAM,
        scale=ScaleStatus.UNSCALED, metres_per_unit=1.0, work_dir=tmp_path / "w", config={},
    )
    assert inp.num_views == 2
    for view in inp.views:
        expected = -view.R_wc.T @ view.t_wc
        assert np.allclose(view.camera_center, expected)
    assert np.isclose(np.linalg.norm(inp.views[1].camera_center), 1.0)


def test_transposed_rotation_changes_the_camera_centre() -> None:
    """A transposed `R_wc` is still a valid rotation, so orthonormality cannot catch it — the
    camera centre can. This is the check a backend contract test must use."""
    recon, index = _recon_two_views()
    payload, _ = build_camera_models(
        reconstruction=recon, index=index, processed_names=["a.jpg", "b.jpg"],
        colmap_version="4.2.1", colmap_sha256="x", sparse_rel="s", run_id=None,
    )
    row = payload["views"][1]
    R = np.asarray(row["R_wc"])
    t = np.asarray(row["t_wc"])
    right_centre = -R.T @ t
    wrong_centre = -R @ t  # what a transposed read would produce
    assert np.linalg.norm(right_centre - wrong_centre) > 0.05


def test_load_camera_models_rejects_bad_matrices(tmp_path: Path) -> None:
    good = {
        "schema_version": 1,
        "extrinsic_convention": "world_to_cam",
        "views": [
            {
                "image_name": "a.jpg", "K": np.eye(3).tolist(),
                "R_wc": np.eye(3).tolist(), "t_wc": [0.0, 0.0, 0.0],
            }
        ],
    }
    path = tmp_path / "ok.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    assert load_camera_models(path)["views"][0]["image_name"] == "a.jpg"

    bad = json.loads(json.dumps(good))
    bad["views"][0]["R_wc"] = (2 * np.eye(3)).tolist()  # not a rotation
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(StageError, match="not a rotation"):
        load_camera_models(bad_path)

    wrong_convention = json.loads(json.dumps(good))
    wrong_convention["extrinsic_convention"] = "cam_to_world"
    path2 = tmp_path / "wrong.json"
    path2.write_text(json.dumps(wrong_convention), encoding="utf-8")
    with pytest.raises(StageError, match="world_to_cam"):
        load_camera_models(path2)


def test_intrinsics_are_scaled_to_original_pixels() -> None:
    recon, _ = _recon_two_views()
    recon.cameras[1].width, recon.cameras[1].height = 960, 540  # COLMAP worked on a half-size copy
    index = _index([("a.jpg", 1920, 1080), ("b.jpg", 1920, 1080)])
    payload, _ = build_camera_models(
        reconstruction=recon, index=index, processed_names=["a.jpg", "b.jpg"],
        colmap_version="4.2.1", colmap_sha256=None, sparse_rel="s", run_id=None,
    )
    row = payload["views"][0]
    K = np.asarray(row["K"])
    assert K[0, 0] == pytest.approx(3000.0)   # 1500 * 2
    assert K[1, 1] == pytest.approx(3000.0)
    assert K[0, 2] == pytest.approx(1920.0)   # 960 * 2
    assert K[1, 2] == pytest.approx(1080.0)
    assert row["k_scale"] == [2.0, 2.0]


def test_scale_intrinsics_is_identity_for_equal_sizes() -> None:
    K = np.array([[100.0, 0, 50.0], [0, 100.0, 40.0], [0, 0, 1]])
    scaled, factors = scale_intrinsics(K, (100, 80), (100, 80))
    assert np.allclose(scaled, K)
    assert factors == [1.0, 1.0]


def test_unregistered_views_are_reported_not_invented() -> None:
    recon, _ = _recon_two_views()
    index = _index([("a.jpg", 1920, 1080), ("b.jpg", 1920, 1080), ("c.jpg", 1920, 1080)])
    payload, unregistered = build_camera_models(
        reconstruction=recon, index=index, processed_names=["a.jpg", "b.jpg", "c.jpg"],
        colmap_version="4.2.1", colmap_sha256=None, sparse_rel="s", run_id=None,
    )
    assert [row["image_name"] for row in unregistered] == ["c.jpg"]
    assert unregistered[0]["reason"] == "no_match"
    assert [row["image_name"] for row in payload["views"]] == ["a.jpg", "b.jpg"]
    assert payload["counts"]["registered"] == 2
    assert payload["counts"]["views"] == 3


def test_distortion_comes_from_colmap_extra_parameter_indices() -> None:
    recon, index = _recon_two_views()
    payload, _ = build_camera_models(
        reconstruction=recon, index=index, processed_names=["a.jpg", "b.jpg"],
        colmap_version="4.2.1", colmap_sha256=None, sparse_rel="s", run_id=None,
    )
    assert payload["views"][0]["distortion"] == [-0.08, 0.01, 0.001, -0.002]


def test_pycolmap_callable_accessors_are_supported() -> None:
    """pycolmap 4.2 exposes ``image.cam_from_world()`` and ``camera.extra_params_idxs()`` as
    methods; both were AttributeErrors once. A property-style build must keep working too."""

    class _Cam:
        camera_id = 1
        width = 100
        height = 80
        model_name = "OPENCV"
        params = [50.0, 50.0, 50.0, 40.0, -0.1, 0.01, 0.0, 0.0]

        def calibration_matrix(self):
            return np.array([[50.0, 0.0, 50.0], [0.0, 50.0, 40.0], [0.0, 0.0, 1.0]])

        def extra_params_idxs(self):  # method, not a field
            return [4, 5, 6, 7]

        def img_from_cam(self, xyz):  # pragma: no cover - no observations in this fixture
            return np.zeros((1, 2))

    class _Rig:
        rotation = _Rotation(np.eye(3))
        translation = np.zeros(3)

    class _Img:
        image_id = 1
        name = "a.jpg"
        camera_id = 1
        num_points3D = 0
        points2D: list = []

        def cam_from_world(self):  # method, not a field
            return _Rig()

    class _Rec:
        cameras = {1: _Cam()}
        images = {1: _Img()}
        points3D: dict = {}

        def num_reg_images(self):
            return 1

    payload, unregistered = build_camera_models(
        reconstruction=_Rec(), index=_index([("a.jpg", 100, 80)]),
        processed_names=["a.jpg"], colmap_version=None, colmap_sha256=None,
        sparse_rel="s", run_id=None,
    )
    assert unregistered == []
    row = payload["views"][0]
    assert row["distortion"] == [-0.1, 0.01, 0.0, 0.0]
    assert np.allclose(np.asarray(row["R_wc"]), np.eye(3))
    assert row["num_points3d"] == 0


# -- report --------------------------------------------------------------------------------------


def test_component_stats_finds_disconnected_models() -> None:
    camera = _Camera()
    images = {
        1: _Image(image_id=1, name="a.jpg", camera_id=1, R=np.eye(3), t=np.zeros(3),
                  points2D=[_Point2D([0, 0], 1)]),
        2: _Image(image_id=2, name="b.jpg", camera_id=1, R=np.eye(3), t=np.zeros(3),
                  points2D=[_Point2D([0, 0], 1)]),
        3: _Image(image_id=3, name="c.jpg", camera_id=1, R=np.eye(3), t=np.zeros(3),
                  points2D=[_Point2D([0, 0], 2)]),
        4: _Image(image_id=4, name="d.jpg", camera_id=1, R=np.eye(3), t=np.zeros(3),
                  points2D=[_Point2D([0, 0], 2)]),
    }
    recon = _Reconstruction({1: camera}, images, {1: _Point3D([0, 0, 1]), 2: _Point3D([1, 1, 1])})
    stats = component_stats(recon)
    assert stats["count"] == 2
    assert stats["sizes"] == [2, 2]
    assert stats["largest"] == 2


def test_report_quotes_registration_and_error() -> None:
    recon, _ = _recon_two_views()
    index = _index([("a.jpg", 1920, 1080), ("b.jpg", 1920, 1080), ("c.jpg", 1920, 1080)])
    payload, unregistered = build_camera_models(
        reconstruction=recon, index=index, processed_names=["a.jpg", "b.jpg", "c.jpg"],
        colmap_version="4.2.1", colmap_sha256=None, sparse_rel="s", run_id="r",
    )
    report = build_report(
        reconstruction=recon, camera_payload=payload, unregistered=unregistered,
        processed_names=["a.jpg", "b.jpg", "c.jpg"], timings={"mapping_s": 1.0},
        applied={"max_image_size": 2000}, params={}, warnings=[], run_id="r", data_root="data",
    )
    assert report["counts"]["n_input"] == 3
    assert report["counts"]["n_registered"] == 2
    assert report["counts"]["registered_fraction"] == pytest.approx(2 / 3, abs=1e-4)
    assert report["reprojection"]["mean_reproj_err_px"] == 0.5
    assert report["structure"]["components"]["count"] == 1
    assert report["unregistered"][0]["image_name"] == "c.jpg"


def test_single_camera_auto_splits_a_zoom_series_by_exif_focal() -> None:
    """F7: same body/model and image size but two focal lengths -> two cameras, not one."""
    from obj3d.cameras.stage import decide_single_camera

    names = ["wide.jpg", "tele.jpg"]
    manifest = {
        "wide.jpg": {"exif": {"make": "Canon", "model": "EOS", "focal_length_35mm": 35.0}},
        "tele.jpg": {"exif": {"make": "Canon", "model": "EOS", "focal_length_35mm": 70.0}},
    }
    single, info = decide_single_camera(
        mode="auto", manifest_by_name=manifest, names=names, sizes={(6000, 4000)}
    )
    assert single is False
    assert info["signature_count"] == 2
    assert info["distinct_focals"] == [35.0, 70.0]
    assert "signatures" in info["reason"]


def test_single_camera_auto_requires_a_known_focal() -> None:
    """F7: when the focal length is absent the lens is unknown -> do not force one camera."""
    from obj3d.cameras.stage import decide_single_camera

    names = ["a.jpg", "b.jpg"]
    manifest = {
        "a.jpg": {"exif": {"make": "Canon", "model": "EOS"}},
        "b.jpg": {"exif": {"make": "Canon", "model": "EOS"}},
    }
    single, info = decide_single_camera(
        mode="auto", manifest_by_name=manifest, names=names, sizes={(6000, 4000)}
    )
    assert single is False
    assert info["focal_missing"] == names
    assert "absent" in info["reason"]


def test_single_camera_auto_accepts_one_body_and_one_focal() -> None:
    from obj3d.cameras.stage import decide_single_camera

    names = ["a.jpg", "b.jpg"]
    manifest = {
        name: {"exif": {"make": "Canon", "model": "EOS", "focal_length_35mm": 35.0}}
        for name in names
    }
    single, info = decide_single_camera(
        mode="auto", manifest_by_name=manifest, names=names, sizes={(6000, 4000)}
    )
    assert single is True
    assert info["value"] is True
