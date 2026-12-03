"""Config: merge order, validation and hash semantics (ARCHITECTURE.md §5.1)."""

from __future__ import annotations

import pytest

from obj3d.config import ConfigError, deep_merge, load_config


def test_deep_merge_replaces_lists_and_keeps_siblings() -> None:
    base = {"a": {"b": 1, "c": [1, 2]}, "d": 3}
    merged = deep_merge(base, {"a": {"c": [9]}})
    assert merged == {"a": {"b": 1, "c": [9]}, "d": 3}
    # no aliasing: mutating the result must not touch the base
    merged["a"]["b"] = 99
    assert base["a"]["b"] == 1


def test_profile_overrides_defaults() -> None:
    cfg = load_config(profile="gpu_standard", use_local=False)
    assert cfg.get("detect.max_image_size") == 1024
    assert cfg.get("run.threads") == 6
    assert cfg.profile == "gpu_standard"
    # untouched keys still come from default.yaml
    assert cfg.get("segment.points_per_side") == 16


def test_unknown_profile_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="unknown profile"):
        load_config(profile="does-not-exist", use_local=False)


def test_unknown_section_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown config section"):
        load_config(overrides={"not_a_section": {"x": 1}}, use_local=False)


def test_two_targets_are_rejected() -> None:
    with pytest.raises(ConfigError, match="more than one"):
        load_config(
            overrides={"run": {"target": {"prompt": "car", "category": "car"}}}, use_local=False
        )


def test_hash_ignores_paths_log_level_and_run_id() -> None:
    base = load_config(use_local=False)
    noisy = load_config(
        overrides={
            "paths": {"output": "elsewhere", "weights": "w2"},
            "run": {"log_level": "DEBUG", "id": "run-42"},
        },
        use_local=False,
    )
    assert base.hash == noisy.hash


def test_hash_changes_with_ingest_parameters_and_exclusions() -> None:
    base = load_config(use_local=False)
    stricter = load_config(overrides={"ingest": {"blur_laplacian_min": 90.0}}, use_local=False)
    excluded = load_config(overrides={"run": {"exclude_views": ["a.jpg"]}}, use_local=False)
    assert base.hash != stricter.hash
    assert base.hash != excluded.hash
    assert base.hash.startswith("sha256:")


def test_exclude_views_must_be_strings() -> None:
    with pytest.raises(ConfigError, match="exclude_views"):
        load_config(overrides={"run": {"exclude_views": [1, 2]}}, use_local=False)


def test_coverage66_profile_enables_the_iteration2_switches() -> None:
    cfg = load_config(profile="coverage66_exhaustive", use_local=False)
    assert cfg.get("cameras.matcher") == "exhaustive"
    assert cfg.get("cameras.quadratic_overlap") is True
    assert cfg.get("identity.recheck.propagate") is True
    assert cfg.get("isolate.hole_fill.enabled") is True
    assert cfg.get("reconstruction.mesh.poisson_trim") == 4.0
    # PR #31's hard polarity gate must survive the profile merge
    assert cfg.get("reconstruction.dense.fusion.mask_smoke_min_ratio") == 0.80


def test_hole_fill_is_off_in_the_default_config() -> None:
    cfg = load_config(use_local=False)
    assert cfg.get("isolate.hole_fill.enabled") is False
    assert cfg.get("identity.recheck.propagate") is True
    assert cfg.get("cameras.loop_detection") is False
