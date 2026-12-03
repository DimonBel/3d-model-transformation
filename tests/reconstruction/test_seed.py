"""Tests for the mask-seeded sparse fallback (no SfM points in the contract)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synthetic import make_input, make_scene

from obj3d.reconstruction.backends.photogrammetry.seed import seed_from_masks
from obj3d.reconstruction.base import ReconstructionError


def test_seed_from_masks_produces_tracked_points(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=5, width=320, height=240)
    inp = make_input(scene, tmp_path / "work")
    seed = seed_from_masks(inp, grid=3)
    assert seed.source == "mask_centroid_triangulation"
    assert len(seed.points) >= 10
    assert seed.global_depth_range is not None
    low, high = seed.global_depth_range
    assert 0 < low < high
    # cameras are at radius 5; the object is at the origin.
    assert 2.0 < low < 5.5 < high < 12.0
    for point in seed.points:
        assert len(point.observations) >= 2
        names = [obs.image_name for obs in point.observations]
        assert len(names) == len(set(names))
        assert all(name in scene.image_names for name in names)
        # a seed point near the visual hull, not a far outlier
        assert max(abs(v) for v in point.xyz) < 3.0
    # every view must have a depth range (otherwise COLMAP gets depth_min=-1)
    assert set(seed.depth_ranges) == {view.view_id for view in scene.views}


def test_seed_points_project_inside_canonical_masks(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=4, width=240, height=180)
    inp = make_input(scene, tmp_path / "work")
    seed = seed_from_masks(inp, grid=3)
    from PIL import Image

    for point in seed.points[:10]:
        X = np.asarray(point.xyz)
        for view in scene.views:
            intr = inp.intrinsics_of(view)
            xc = view.R_wc @ X + view.t_wc
            if xc[2] <= 0:
                continue
            u = intr.fx * xc[0] / xc[2] + intr.cx
            v = intr.fy * xc[1] / xc[2] + intr.cy
            if 0 <= u < view.width and 0 <= v < view.height:
                mask = np.asarray(Image.open(view.mask_path))
                assert mask[int(v), int(u)] > 127


def test_seed_needs_two_views(tmp_path: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=1, width=160, height=120)
    inp = make_input(scene, tmp_path / "work")
    with pytest.raises(ReconstructionError, match="at least two views"):
        seed_from_masks(inp, grid=3)
