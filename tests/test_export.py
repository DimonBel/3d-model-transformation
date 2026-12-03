"""Export: GLB/OBJ/PLY contract on generated meshes (ARCHITECTURE.md §2.2).

The textured fixture is an OBJ+MTL+PNG triplet because that is what COLMAP's ``mesh_texturer``
produces and what the P1 pipeline will actually hand to export. PLY is covered separately,
including its limitation (texcoords survive a PLY round-trip, the image does not).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import trimesh

from obj3d.export.mesh import material_image
from obj3d.export.stage import run
from obj3d.export.up import estimate_up


def _export(ctx, mesh_path, **overrides):
    ctx.config.data["export"].update({"source_mesh": str(mesh_path), **overrides})
    return run(ctx.config, ctx)


def test_export_writes_glb_with_one_mesh_and_uvs(cube_obj, ctx_factory) -> None:
    ctx = ctx_factory()
    _export(ctx, cube_obj)
    glb = ctx.output_root / "final" / "object.glb"
    assert glb.is_file() and glb.stat().st_size > 0

    scene = trimesh.load(str(glb), force="scene")
    assert isinstance(scene, trimesh.Scene)
    assert len(scene.geometry) == 1
    mesh = next(iter(scene.geometry.values()))
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.faces) == 12
    assert mesh.visual.kind == "texture"
    assert mesh.visual.uv is not None and len(mesh.visual.uv) == len(mesh.vertices)
    image = material_image(mesh.visual.material)
    assert image is not None
    assert image.size == (8, 8)  # the real atlas, not a placeholder


def test_export_does_not_ship_a_placeholder_texture(cube_ply, ctx_factory) -> None:
    """PLY keeps texcoords but loses the image; trimesh then returns a 2x2 placeholder.

    Publishing that as a texture would be the "plausible but wrong" output the project forbids,
    so export must drop it and say so in metadata + warnings.
    """
    ctx = ctx_factory()
    _export(ctx, cube_ply)
    metadata = json.loads((ctx.output_root / "final" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["texture"]["count"] == 0
    assert any("placeholder" in w for w in metadata["warnings"])
    scene = trimesh.load(str(ctx.output_root / "final" / "object.glb"), force="scene")
    mesh = next(iter(scene.geometry.values()))
    assert material_image(getattr(mesh.visual, "material", None)) is None
    assert mesh.visual.kind != "texture"


def test_export_warns_when_the_mesh_is_untextured(cube_ply, ctx_factory) -> None:
    """A geometry-only GLB is allowed, but it is never a silent "textured export: ok" (D6)."""
    ctx = ctx_factory()
    result = _export(ctx, cube_ply)
    warning = "mesh has no texture; output is geometry only"
    assert result.status == "ok"
    assert warning in result.warnings
    metadata = json.loads((ctx.output_root / "final" / "metadata.json").read_text(encoding="utf-8"))
    assert warning in metadata["warnings"]
    assert metadata["texture"]["count"] == 0


def test_export_writes_obj_triplet_with_portable_references(cube_obj, ctx_factory) -> None:
    ctx = ctx_factory()
    _export(ctx, cube_obj)
    final = ctx.output_root / "final"
    obj = (final / "object.obj").read_text(encoding="ascii")
    mtl_path = final / "object.mtl"
    assert mtl_path.is_file()
    mtl = mtl_path.read_text(encoding="ascii")
    assert "mtllib object.mtl" in obj
    assert "usemtl material_0" in obj
    assert "map_Kd object_texture_0.png" in mtl
    assert (final / "object_texture_0.png").is_file()
    assert "vt " in obj and "vn " in obj

    loaded = trimesh.load(str(final / "object.obj"), force="mesh", process=False)
    assert len(loaded.faces) == 12
    assert loaded.visual.uv is not None
    assert material_image(loaded.visual.material) is not None


def test_export_writes_ply_and_metadata(cube_obj, ctx_factory) -> None:
    ctx = ctx_factory()
    _export(ctx, cube_obj)
    final = ctx.output_root / "final"
    assert (final / "object.ply").is_file()
    metadata = json.loads((final / "metadata.json").read_text(encoding="utf-8"))
    evaluation = json.loads((final / "evaluation.json").read_text(encoding="utf-8"))
    for key in (
        "schema_version",
        "created_at",
        "method",
        "units",
        "up",
        "geometry",
        "texture",
        "bounds",
        "source_images",
        "isolation",
        "versions",
        "warnings",
    ):
        assert key in metadata, key
    assert metadata["geometry"]["faces"] == 12
    assert metadata["texture"]["count"] == 1
    assert metadata["isolation"] is None  # never claim isolation that did not run (F1)
    assert evaluation["ground_truth"] is False
    assert evaluation["proxy_metrics_do_not_prove_geometric_accuracy"] is True


def test_export_centres_the_object_at_the_origin(cube_obj, ctx_factory) -> None:
    ctx = ctx_factory()
    _export(ctx, cube_obj)
    metadata = json.loads((ctx.output_root / "final" / "metadata.json").read_text(encoding="utf-8"))
    centre = np.asarray(metadata["bounds"]["centre"], dtype=float)
    assert np.allclose(centre, 0.0, atol=1e-6)
    size = np.asarray(metadata["bounds"]["size"], dtype=float)
    assert np.allclose(size, 2.0, atol=1e-6)


def test_export_records_up_decision_honestly(cube_obj, ctx_factory) -> None:
    """A cube has no dominant plane (max normal share ~1/3 with tol 10 deg), so no rotation is
    applied at the default threshold — and the metadata says so instead of silently rotating."""
    ctx = ctx_factory()
    _export(ctx, cube_obj)
    metadata = json.loads((ctx.output_root / "final" / "metadata.json").read_text(encoding="utf-8"))
    up = metadata["up"]
    assert up["applied"] is False
    assert metadata["units"]["output_up_axis"] is None
    assert any("up axis not applied" in w for w in metadata["warnings"])


def test_export_stats_and_run_manifest(cube_obj, ctx_factory) -> None:
    ctx = ctx_factory()
    _export(ctx, cube_obj)
    stats = json.loads((ctx.output_root / "final" / "stats.json").read_text(encoding="utf-8"))
    assert stats["stage"] == "export"
    assert stats["counters"]["faces"] == 12
    assert stats["counters"]["glb_bytes"] > 0
    assert stats["runtime_s"] >= 0
    assert stats["peak_rss_mb"] and stats["peak_rss_mb"] > 10
    manifest = json.loads((ctx.output_root / "run_manifest.json").read_text(encoding="utf-8"))
    assert "export" in manifest["stages"]


def test_export_requires_a_mesh_when_isolate_is_enabled(ctx_factory) -> None:
    """F1: never silently pick a pre-isolation mesh."""
    from obj3d.errors import StageError

    ctx = ctx_factory()
    ctx.config.data["isolate"]["enabled"] = True
    ctx.config.data["export"].pop("source_mesh", None)
    with pytest.raises(StageError, match="explicit --mesh"):
        run(ctx.config, ctx)


def test_export_replaces_final_atomically(cube_obj, ctx_factory) -> None:
    ctx = ctx_factory()
    _export(ctx, cube_obj)
    first = (ctx.output_root / "final" / "object.glb").stat().st_mtime_ns
    _export(ctx, cube_obj)
    second = (ctx.output_root / "final" / "object.glb").stat().st_mtime_ns
    assert second >= first
    leftovers = [p.name for p in ctx.output_root.iterdir() if p.name.startswith(".final")]
    assert leftovers == []


def test_estimate_up_on_a_flat_slab_is_confident() -> None:
    """A 10x10x0.2 slab has one dominant face pair (normals along Z) -> high confidence."""
    slab = trimesh.creation.box(extents=(10.0, 10.0, 0.2))
    result = estimate_up(slab, normal_tolerance_deg=10.0, min_inlier_ratio=0.15)
    assert result["up_confidence"] > 0.6
    assert result["up_axis_estimated"] is True
    assert abs(abs(result["world_up"][2]) - 1.0) < 1e-6


def test_estimate_up_follows_the_geometry_not_a_fixed_axis() -> None:
    """Rotating the object must rotate the estimate: this is the whole point of ADR-004."""
    slab = trimesh.creation.box(extents=(10.0, 10.0, 0.2))  # thin along Z
    rotated = slab.copy()
    rotated.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1.0, 0.0, 0.0]))
    result = estimate_up(rotated, normal_tolerance_deg=10.0)
    assert abs(abs(result["world_up"][1]) - 1.0) < 1e-6
    assert result["up_confidence"] > 0.6


def test_estimate_up_is_deterministic() -> None:
    slab = trimesh.creation.box(extents=(10.0, 10.0, 0.2))
    a = estimate_up(slab, seed=0)
    b = estimate_up(slab, seed=0)
    assert a == b
