"""Backend-level unit tests that do not need a GPU."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from synthetic import make_input, make_scene

from obj3d.reconstruction.backends.photogrammetry import PhotogrammetryBackend
from obj3d.reconstruction.backends.photogrammetry.backend import (
    _dedupe_warnings,
    _jsonable,
    _run_signature,
)
from obj3d.reconstruction.backends.photogrammetry.config import resolve_config
from obj3d.reconstruction.backends.photogrammetry.model_io import Observation, SparsePoint
from obj3d.reconstruction.base import ReconstructionError


def test_is_available_never_raises() -> None:
    available, reason = PhotogrammetryBackend().is_available()
    assert isinstance(available, bool)
    assert isinstance(reason, str) and reason
    assert PhotogrammetryBackend.name == "photogrammetry"
    assert PhotogrammetryBackend.consumes_masks is True
    assert PhotogrammetryBackend.requires_gpu is False


def test_missing_mask_is_rejected(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3)
    inp = make_input(scene, tmp_path / "work")
    views = list(inp.views)
    views[0] = dataclasses.replace(views[0], mask_path=tmp_path / "missing.png")
    bad = dataclasses.replace(inp, views=tuple(views))
    with pytest.raises(ReconstructionError, match="mask not found"):
        PhotogrammetryBackend._validate_input(bad, resolve_config(None))


def test_single_view_is_rejected(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=1)
    inp = make_input(scene, tmp_path / "work")
    with pytest.raises(ReconstructionError, match="at least 2 views"):
        PhotogrammetryBackend._validate_input(inp, resolve_config(None))


def test_jsonable_handles_paths_and_nan() -> None:
    payload = {
        "path": Path("a/b"),
        "nan": float("nan"),
        "array": np.array([1.0, 2.0]),
        "numpy": np.float32(3.5),
    }
    out = _jsonable(payload)
    assert out["path"] == str(Path("a/b"))
    assert out["nan"] is None
    assert out["array"] == [1.0, 2.0]
    assert out["numpy"] == 3.5


def test_warning_dedupe_strips_and_preserves_order() -> None:
    warnings = _dedupe_warnings(["one", " two ", "one", "", "two"])
    assert warnings == ["one", "two"]


def test_run_signature_changes_with_config(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3)
    inp = make_input(scene, tmp_path / "work")
    a = _run_signature(inp, resolve_config({"mesh": {"poisson_depth": 8}}))
    b = _run_signature(inp, resolve_config({"mesh": {"poisson_depth": 9}}))
    assert a != b


def test_global_depth_range_from_points(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3)
    inp = make_input(scene, tmp_path / "work")
    point = SparsePoint(
        point_id=1,
        xyz=(0.0, 0.0, 0.0),
        observations=tuple(Observation(n, scene.width / 2, scene.height / 2) for n in scene.image_names),
    )
    low, high = PhotogrammetryBackend._global_depth_range(inp, [point], (0.5, 1.8))
    assert 2.0 < low < 5.0 < high < 10.0
