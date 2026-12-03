"""Unit/integration tests for mask polarity, naming and undistorted consumer copies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from synthetic import make_input, make_scene

from obj3d.reconstruction.backends.photogrammetry.masks import (
    area_ratio,
    dilate_mask,
    fused_points_inside_masks,
    mask_smoke_gate,
    prepare_undistorted_masks,
    read_mask,
)
from obj3d.reconstruction.backends.photogrammetry.runner import CommandRunner
from obj3d.reconstruction.base import ReconstructionError


def test_read_mask_thresholds_and_normalises(tmp_path: Path) -> None:
    path = tmp_path / "mask.png"
    array = np.zeros((6, 8), dtype=np.uint8)
    array[2:5, 2:6] = 255
    Image.fromarray(array, mode="L").save(path)
    mask = read_mask(path, expected=(8, 6))
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}
    assert area_ratio(mask) == pytest.approx(12 / 48)


def test_read_mask_normalises_binary_values(tmp_path: Path) -> None:
    path = tmp_path / "binary.png"
    array = np.zeros((4, 4), dtype=np.uint8)
    array[1:3, 1:3] = 1
    Image.fromarray(array, mode="L").save(path)
    mask = read_mask(path)
    assert mask.max() == 255
    assert area_ratio(mask) == pytest.approx(0.25)


def test_mask_shape_mismatch_raises(tmp_path: Path) -> None:
    path = tmp_path / "small.png"
    Image.fromarray(np.full((4, 4), 255, dtype=np.uint8), mode="L").save(path)
    with pytest.raises(ReconstructionError, match="expected"):
        read_mask(path, expected=(8, 6))


def test_dilate_grows_mask_without_wrapping() -> None:
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[4:6, 4:6] = 255
    grown = dilate_mask(mask, 1)
    assert grown.sum() > mask.sum()
    assert grown[0, 0] == 0
    assert grown[4:6, 4:6].min() == 255
    assert grown[3:7, 3:7].max() == 255


def test_fused_points_inside_canonical_masks(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3, width=160, height=120)
    inp = make_input(scene, tmp_path / "work")
    points = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.1], [0.0, 0.0, 0.0]])
    ratio, good = fused_points_inside_masks(inp, points, None, min_views=1)
    assert ratio == pytest.approx(1.0)
    assert good == len(points)


def test_mask_undistortion_identity_for_pinhole(tmp_path: Path, colmap_binary: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=3, width=160, height=120, focal=180)
    inp = make_input(scene, tmp_path / "work")
    runner = CommandRunner(inp.work_dir / "logs")
    runner.colmap_binary = colmap_binary
    preparation = prepare_undistorted_masks(
        inp,
        work_dir=inp.work_dir,
        runner=runner,
        binary=colmap_binary,
        colmap_cfg={"threads": -1},
        masks_cfg={
            "threshold": 127,
            "dilate_px": 0,
            "min_area_ratio": 0.001,
            "max_area_ratio": 0.98,
            "polarity": "verify",
        },
        max_image_size=160,
        camera_ids={},
    )
    for view in scene.views:
        produced = preparation.directory / f"{view.image_name}.png"
        assert produced.is_file(), "fusion consumer masks must be flat <image_name>.png"
        mask = read_mask(produced)
        assert mask.shape == (view.height, view.width)
        source = read_mask(Path(view.mask_path), expected=(view.width, view.height))
        assert area_ratio(mask) == pytest.approx(area_ratio(source), abs=0.01)
    assert preparation.metadata["method"] == "colmap_image_undistorter_same_model"
    # Area is inversion-invariant, so mask prep may only report consistency; the post-fusion
    # smoke gate is what sets polarity_verified (review F3).
    assert preparation.metadata["area_consistent"] is True
    assert preparation.metadata["polarity_verified"] is False
    assert preparation.metadata["consumer_naming"] == "<image_name>.png (flat)"


def test_inverted_masks_collapse_the_post_fusion_smoke_ratio(tmp_path: Path) -> None:
    """F3: inversion is area-preserving, so only the fused-point/mask ratio catches it."""
    scene = make_scene(tmp_path / "scene", views=3, width=160, height=120)
    inp = make_input(scene, tmp_path / "work")
    object_points = np.array(
        [[0.0, 0.0, 0.0], [0.2, 0.1, 0.1], [-0.2, -0.1, 0.2], [0.0, 0.3, -0.1]]
    )
    ratio_ok, good_ok = fused_points_inside_masks(inp, object_points, None, min_views=1)
    assert ratio_ok == pytest.approx(1.0)
    assert good_ok == len(object_points)

    for view in scene.views:  # invert every canonical mask in place
        mask = read_mask(Path(view.mask_path), expected=(view.width, view.height))
        Image.fromarray(255 - mask, mode="L").save(view.mask_path)
    ratio_inverted, _ = fused_points_inside_masks(inp, object_points, None, min_views=1)
    # The backend's hard gate is 0.80 by default; inverted masks must fail it.
    assert ratio_inverted < 0.80
    with pytest.raises(ReconstructionError, match="mask smoke test failed"):
        mask_smoke_gate(
            ratio_inverted,
            min_ratio=0.80,
            fused_ply=tmp_path / "fused.ply",
            fusion_mask_dir=tmp_path / "masks_undistorted",
            mask_dir=inp.mask_dir,
        )
    assert mask_smoke_gate(
        ratio_ok,
        min_ratio=0.80,
        fused_ply=tmp_path / "fused.ply",
        fusion_mask_dir=tmp_path / "masks_undistorted",
        mask_dir=inp.mask_dir,
    )["passed"] is True
