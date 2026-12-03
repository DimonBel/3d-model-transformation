"""The frozen base.py contract must hold exactly (ARCHITECTURE.md §3, v1.1.0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from obj3d.reconstruction.base import (
    CONTRACT_VERSION,
    BackendUnavailable,
    DatasetMetadata,
    ExtrinsicConvention,
    Intrinsics,
    MaskState,
    ReconstructionInput,
    ReconstructionResult,
    ReconstructionStats,
    ScaleStatus,
    View,
    available_backends,
    get_backend,
    register_backend,
)


def _intrinsics() -> Intrinsics:
    return Intrinsics(
        camera_id=1,
        model="PINHOLE",
        width=640,
        height=480,
        params=(500.0, 500.0, 320.0, 240.0),
        K=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
    )


def _view(view_id: int = 0, state: MaskState = MaskState.CLEAN) -> View:
    return View(
        view_id=view_id,
        image_id=view_id + 1,
        camera_id=1,
        image_name=f"IMG_{view_id:04d}.jpg",
        image_path=Path("data/scene/IMG_0000.jpg"),
        mask_path=Path("output/masks/IMG_0000.png"),
        width=640,
        height=480,
        R_wc=np.eye(3),
        t_wc=np.zeros(3),
        mask_area_ratio=0.25,
        mask_state=state,
    )


def _input(views: tuple[View, ...], tmp_path: Path) -> ReconstructionInput:
    metadata = DatasetMetadata(
        dataset_name="scene",
        scene_dir=tmp_path,
        manifest_path=tmp_path / "manifest.json",
        index_path=tmp_path / "index.json",
        camera_report_path=tmp_path / "report.json",
    )
    return ReconstructionInput(
        dataset=metadata,
        image_dir=tmp_path,
        mask_dir=tmp_path,
        views=views,
        cameras={1: _intrinsics()},
        extrinsic_convention=ExtrinsicConvention.WORLD_TO_CAM,
        scale=ScaleStatus.UNSCALED,
        metres_per_unit=1.0,
        work_dir=tmp_path / "work",
        config={},
    )


def test_contract_version() -> None:
    assert CONTRACT_VERSION == "1.1.0"


def test_camera_centre_matches_world_to_camera_convention() -> None:
    view = View(
        view_id=0,
        image_id=1,
        camera_id=1,
        image_name="a.jpg",
        image_path=Path("a.jpg"),
        mask_path=Path("a.png"),
        width=64,
        height=48,
        R_wc=np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        t_wc=np.array([1.0, 2.0, 3.0]),
        mask_area_ratio=0.1,
    )
    expected = -view.R_wc.T @ view.t_wc
    assert np.allclose(view.camera_center, expected)


def test_absent_views_are_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="ABSENT"):
        _input((_view(0, MaskState.ABSENT),), tmp_path)


def test_views_must_be_dense_and_known(tmp_path) -> None:
    with pytest.raises(ValueError, match="dense 0..N-1"):
        _input((_view(1),), tmp_path)
    bad = _view(0)
    object.__setattr__(bad, "camera_id", 99)
    with pytest.raises(ValueError, match="unknown camera"):
        _input((bad,), tmp_path)


def test_intrinsics_and_view_shape_checks() -> None:
    with pytest.raises(ValueError, match="K must be 3x3"):
        Intrinsics(camera_id=1, model="PINHOLE", width=10, height=10, params=(), K=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="R_wc must be 3x3"):
        View(
            view_id=0,
            image_id=1,
            camera_id=1,
            image_name="a.jpg",
            image_path=Path("a.jpg"),
            mask_path=Path("a.png"),
            width=10,
            height=10,
            R_wc=np.zeros((2, 2)),
            t_wc=np.zeros(3),
        )


def test_metric_scale_requires_unit_metres(tmp_path) -> None:
    metadata = DatasetMetadata(
        dataset_name="s",
        scene_dir=tmp_path,
        manifest_path=tmp_path / "m.json",
        index_path=tmp_path / "i.json",
        camera_report_path=tmp_path / "r.json",
    )
    with pytest.raises(ValueError, match="metres_per_unit == 1.0"):
        ReconstructionInput(
            dataset=metadata,
            image_dir=tmp_path,
            mask_dir=tmp_path,
            views=(_view(0),),
            cameras={1: _intrinsics()},
            extrinsic_convention=ExtrinsicConvention.WORLD_TO_CAM,
            scale=ScaleStatus.METRIC,
            metres_per_unit=1.5,
            work_dir=tmp_path / "w",
            config={},
        )


def test_cam_to_world_is_not_implemented(tmp_path) -> None:
    metadata = DatasetMetadata(
        dataset_name="s",
        scene_dir=tmp_path,
        manifest_path=tmp_path / "m.json",
        index_path=tmp_path / "i.json",
        camera_report_path=tmp_path / "r.json",
    )
    with pytest.raises(NotImplementedError, match="world_to_cam"):
        ReconstructionInput(
            dataset=metadata,
            image_dir=tmp_path,
            mask_dir=tmp_path,
            views=(_view(0),),
            cameras={1: _intrinsics()},
            extrinsic_convention=ExtrinsicConvention.CAM_TO_WORLD,
            scale=ScaleStatus.UNSCALED,
            metres_per_unit=1.0,
            work_dir=tmp_path / "w",
            config={},
        )


def test_result_validation_rejects_missing_artefacts(tmp_path) -> None:
    result = ReconstructionResult(
        backend="fake",
        backend_version="0.0.1",
        success=True,
        stats=ReconstructionStats(num_faces=1),
        point_cloud_path=tmp_path / "nope.ply",
    )
    with pytest.raises(ValueError, match="missing or empty"):
        result.validate()


def test_result_validation_rejects_success_without_geometry(tmp_path) -> None:
    result = ReconstructionResult(
        backend="fake", backend_version="0.0.1", success=True, stats=ReconstructionStats()
    )
    with pytest.raises(ValueError, match="requires a point cloud"):
        result.validate()


def test_registry_roundtrip_requires_a_real_backend(tmp_path) -> None:
    assert available_backends() == {}  # no backends ship with this build
    with pytest.raises(BackendUnavailable, match="unknown reconstruction backend"):
        get_backend("photogrammetry")

    @register_backend
    class Fake:
        name = "fake"
        version = "0"
        requires_gpu = False
        consumes_masks = True

        def is_available(self):
            return False, "not installed"

        def run(self, inp):  # pragma: no cover - never called
            raise AssertionError

    assert available_backends() == {"fake": (False, "not installed")}
    with pytest.raises(BackendUnavailable, match="backend 'fake' unavailable"):
        get_backend("fake")
