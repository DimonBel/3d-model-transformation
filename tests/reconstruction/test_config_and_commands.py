"""Unit tests: 4 GB-safe config resolution and exact COLMAP argv construction."""

from __future__ import annotations

from pathlib import Path

import pytest

from obj3d.errors import ConfigError
from obj3d.reconstruction.backends.photogrammetry.config import resolve_config
from obj3d.reconstruction.backends.photogrammetry.dense import (
    build_fusion_argv,
    build_patch_match_argv,
)


def _unsafe_override() -> dict:
    return {
        "dense": {
            "max_image_size": 2400,
            "geom_consistency": True,
            "num_samples": 15,
            "fusion": {"check_num_images": 80, "min_num_pixels": 3},
        },
        "mesh": {"poisson_depth": 13},
    }


def test_4gb_safe_defaults() -> None:
    cfg = resolve_config(None)
    assert cfg.preset == "4gb_safe"
    assert cfg.get("dense.max_image_size") == 1600
    assert cfg.get("dense.geom_consistency") is False
    assert cfg.get("dense.num_samples") == 5
    assert cfg.get("dense.fusion.min_num_pixels") == 3
    assert cfg.get("dense.fusion.check_num_images") == 40
    assert cfg.get("mesh.poisson_depth") == 9
    assert cfg.get("mesh.poisson_trim") == 6.0
    assert cfg.get("masks.dilate_px") == 2


def test_4gb_safe_clamps_unsafe_values_and_records_them() -> None:
    cfg = resolve_config(_unsafe_override())
    assert cfg.get("dense.max_image_size") == 1600
    assert cfg.get("dense.geom_consistency") is False
    assert cfg.get("dense.num_samples") == 5
    assert cfg.get("dense.fusion.check_num_images") == 40
    assert cfg.get("mesh.poisson_depth") == 9
    keys = {item["key"] for item in cfg.overrides}
    assert {"dense.max_image_size", "dense.geom_consistency", "dense.num_samples"} <= keys
    assert any("4gb_safe preset overrode" in warning for warning in cfg.warnings)


def test_custom_preset_keeps_explicit_values() -> None:
    override = _unsafe_override()
    override["preset"] = "custom"
    cfg = resolve_config(override)
    assert cfg.get("dense.max_image_size") == 2400
    assert cfg.get("dense.geom_consistency") is True
    assert cfg.get("dense.num_samples") == 15
    assert cfg.get("mesh.poisson_depth") == 13


def test_patch_match_argv_contains_4gb_flags() -> None:
    cfg = resolve_config(None)
    dense = cfg.get("dense")
    argv = build_patch_match_argv(
        "colmap.exe",
        Path("work/dense"),
        dense,
        depth_range=(2.5, 9.0),
        use_explicit_depth=True,
    )
    assert argv[0] == "colmap.exe"
    assert argv[1] == "patch_match_stereo"
    assert "--PatchMatchStereo.max_image_size" in argv
    assert argv[argv.index("--PatchMatchStereo.max_image_size") + 1] == "1600"
    assert argv[argv.index("--PatchMatchStereo.geom_consistency") + 1] == "0"
    assert argv[argv.index("--PatchMatchStereo.num_samples") + 1] == "5"
    assert argv[argv.index("--PatchMatchStereo.depth_min") + 1] == "2.5"
    assert argv[argv.index("--PatchMatchStereo.depth_max") + 1] == "9"


def test_patch_match_argv_without_explicit_depth() -> None:
    cfg = resolve_config(None)
    argv = build_patch_match_argv(
        "colmap.exe", Path("d"), cfg.get("dense"), depth_range=None, use_explicit_depth=False
    )
    assert "--PatchMatchStereo.depth_min" not in argv
    assert "--PatchMatchStereo.depth_max" not in argv


def test_fusion_argv_points_at_flat_mask_dir() -> None:
    cfg = resolve_config(None)
    argv = build_fusion_argv(
        "colmap.exe",
        Path("work/dense"),
        Path("work/dense/fused.ply"),
        Path("work/masks_undistorted"),
        cfg.get("dense"),
        depth_mode="photometric",
    )
    assert argv[1] == "stereo_fusion"
    assert Path(argv[argv.index("--StereoFusion.mask_path") + 1]) == Path("work/masks_undistorted")
    assert argv[argv.index("--input_type") + 1] == "photometric"
    assert argv[argv.index("--StereoFusion.min_num_pixels") + 1] == "3"
    assert argv[argv.index("--StereoFusion.check_num_images") + 1] == "40"
    assert argv[argv.index("--StereoFusion.max_image_size") + 1] == "1600"


def test_fusion_retry_can_override_min_pixels() -> None:
    cfg = resolve_config(None)
    argv = build_fusion_argv(
        "colmap.exe",
        Path("d"),
        Path("f.ply"),
        Path("m"),
        cfg.get("dense"),
        depth_mode="photometric",
        min_num_pixels=1,
    )
    assert argv[argv.index("--StereoFusion.min_num_pixels") + 1] == "1"


@pytest.mark.parametrize(
    "override",
    [
        {"dense": {"fusion": {"min_num_pixels": 20, "max_num_pixels": 5}}},
        {"masks": {"threshold": 300}},
        {"masks": {"dilate_px": -1}},
        {"dense": {"max_image_size": 10}},
        {"dense": {"source_images": "bogus"}},
        {"preset": "bogus"},
        {"dense": {"depth_min": 1.0}},
    ],
)
def test_invalid_config_raises(override: dict) -> None:
    with pytest.raises(ConfigError):
        resolve_config(override)
