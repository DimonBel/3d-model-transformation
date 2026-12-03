"""End-to-end tests on a synthetic 5-view cube (GPU dense / CPU sparse fallback)."""

from __future__ import annotations

from pathlib import Path

import pytest
from synthetic import make_input, make_scene

from obj3d.reconstruction.backends.photogrammetry import PhotogrammetryBackend

pytestmark = [pytest.mark.slow]

_DENSE_CONFIG = {
    "preset": "4gb_safe",
    "dense": {
        "enabled": True,
        "max_image_size": 320,
        "geom_consistency": False,
        "num_samples": 3,
        "num_iterations": 3,
        "fusion": {"check_num_images": 8, "min_num_pixels": 3},
    },
    "mesh": {"method": "poisson", "poisson_depth": 6, "poisson_trim": 0.0},
    "texture": {"enabled": True},
}


@pytest.mark.parametrize("sparse_source", ["seed", "input"])
def test_dense_end_to_end(
    tmp_path: Path,
    colmap_binary: Path,
    require_cuda: None,
    sparse_source: str,
) -> None:
    scene = make_scene(tmp_path / "scene", views=5, width=320, height=240)
    config = {
        **_DENSE_CONFIG,
        "sparse": {"source": "seed" if sparse_source == "seed" else "auto"},
    }
    model_dir = None if sparse_source == "seed" else scene.model_dir
    inp = make_input(
        scene,
        tmp_path / "run" / "work",
        config=config,
        sparse_model_dir=model_dir,
    )

    result = PhotogrammetryBackend().run(inp)

    assert result.success is True
    assert result.stats.num_points > 0
    assert result.stats.num_faces > 0
    assert result.mesh_path is not None and result.mesh_path.is_file()
    assert result.point_cloud_path is not None and result.point_cloud_path.is_file()
    assert result.stats.num_vertices > 0
    assert result.texture_paths, "dense path must produce a texture atlas"
    assert result.texture_paths[0].is_file()
    out_dir = tmp_path / "run"
    for name in ("mesh.ply", "points.ply", "stats.json", "metadata.json", "textured.obj",
                 "textured.mtl", "textured.png"):
        assert (out_dir / name).is_file(), f"missing artefact {name}"

    metadata = result.metadata
    assert metadata["mask_undistort"]["polarity_verified"] is True
    assert metadata["mask_undistort"]["method"] == "colmap_image_undistorter_same_model"
    assert metadata["mask_undistort"]["consumer_naming"] == "<image_name>.png (flat)"
    assert metadata["dense"]["enabled"] is True
    assert metadata["dense"]["depth_maps"] == len(scene.views)
    assert metadata["dense"]["fused_points"] > 0
    assert metadata["fused_points_inside_masks"]["ratio"] > 0.7
    if sparse_source == "seed":
        assert metadata["sparse_source"] == "seed"
        assert metadata["seed_source"] is not None
    else:
        assert metadata["sparse_source"] == "input"
        assert metadata["sparse_source_detail"].startswith("input:")
        assert metadata["input_sparse_model_dir"] is not None
        assert metadata["seed_source"] is None
        assert len(metadata["views_with_sparse_points"]) == len(scene.views)
    assert metadata["sparse_points"] > 0
    assert result.stats.runtime_s > 0
    result.validate()


def test_cpu_sparse_fallback(tmp_path: Path, colmap_binary: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=4, width=240, height=180)
    config = {
        "preset": "4gb_safe",
        "sparse": {"source": "config", "model_dir": str(scene.model_dir)},
        "dense": {"enabled": False},
        "mesh": {"method": "auto"},
    }
    inp = make_input(scene, tmp_path / "run_cpu" / "work", config=config)
    result = PhotogrammetryBackend().run(inp)

    assert result.success is True
    assert result.stats.num_points > 0
    assert result.mesh_path is not None
    assert result.stats.num_faces > 0
    assert result.texture_paths == (), "cpu_light must declare that no dense texture is produced"
    assert any("dense.enabled=false" in warning for warning in result.warnings)
    metadata = result.metadata
    assert metadata["dense"]["enabled"] is False
    assert metadata["sparse_source"] == "input"
    assert metadata["sparse_source_detail"].startswith("config:")
    assert metadata["mesh"]["method"] in {"advancing_front", "delaunay_sparse", "delaunay_dense"}
    assert (tmp_path / "run_cpu" / "points.ply").is_file()
    result.validate()
