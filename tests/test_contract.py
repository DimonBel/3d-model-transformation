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
    assert CONTRACT_VERSION == "1.2.0"


def test_sparse_model_dir_is_optional_and_accepted(tmp_path) -> None:
    """Contract 1.2.0: the COLMAP model directory is optional and read-only."""
    base = _input((_view(0),), tmp_path)
    assert base.sparse_model_dir is None  # default keeps 1.1.0 backends working

    survey = tmp_path / "sparse" / "0"
    survey.mkdir(parents=True)
    with_path = ReconstructionInput(
        dataset=base.dataset,
        image_dir=base.image_dir,
        mask_dir=base.mask_dir,
        views=base.views,
        cameras=base.cameras,
        extrinsic_convention=ExtrinsicConvention.WORLD_TO_CAM,
        scale=ScaleStatus.UNSCALED,
        metres_per_unit=1.0,
        work_dir=base.work_dir,
        config={},
        sparse_model_dir=survey,
    )
    assert with_path.sparse_model_dir == survey
    # nothing else changed by adding the field
    assert with_path.num_views == base.num_views


def test_auxiliary_paths_are_validated_but_optional(tmp_path) -> None:
    mesh = tmp_path / "mesh.ply"
    mesh.write_bytes(b"ply")
    obj = tmp_path / "textured.obj"
    obj.write_bytes(b"o object")

    ok = ReconstructionResult(
        backend="fake", backend_version="0", success=True,
        stats=ReconstructionStats(num_faces=1), mesh_path=mesh, auxiliary_paths=(obj,),
    )
    ok.validate()

    missing = ReconstructionResult(
        backend="fake", backend_version="0", success=True,
        stats=ReconstructionStats(num_faces=1), mesh_path=mesh,
        auxiliary_paths=(tmp_path / "nope.obj",),
    )
    with pytest.raises(ValueError, match="missing or empty"):
        missing.validate()


def test_backend_registry_discovers_photogrammetry() -> None:
    """The CLI/runner must find the backend after importing the package (request §2.2)."""
    from obj3d.reconstruction import available_backends, load_backends

    load_backends()
    registry = available_backends()
    assert "photogrammetry" in registry
    ok, reason = registry["photogrammetry"]
    assert isinstance(ok, bool) and isinstance(reason, str)
    # and the strict accessor resolves it (or reports *why* it cannot run here)
    from obj3d.reconstruction import BackendUnavailable, get_backend

    if ok:
        assert get_backend("photogrammetry").name == "photogrammetry"
    else:  # pragma: no cover - depends on the machine
        with pytest.raises(BackendUnavailable, match="unavailable"):
            get_backend("photogrammetry")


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
    from obj3d.reconstruction import base

    baseline = set(base.available_backends())  # backends may exist (recon-specialist)
    with pytest.raises(BackendUnavailable, match="unknown reconstruction backend"):
        get_backend("does-not-exist")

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

    try:
        assert base.available_backends()["fake"] == (False, "not installed")
        with pytest.raises(BackendUnavailable, match="backend 'fake' unavailable"):
            get_backend("fake")
    finally:  # keep the global registry clean for other tests
        base._REGISTRY.pop("fake", None)
    assert set(base.available_backends()) == baseline
