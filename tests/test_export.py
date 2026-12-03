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


def test_export_component_count_is_never_zero_for_a_nonempty_mesh(cube_ply, ctx_factory) -> None:
    """A zero component count on a valid mesh is a reporting bug, not an empty object."""
    ctx = ctx_factory()
    _export(ctx, cube_ply)
    metadata = json.loads((ctx.output_root / "final" / "metadata.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ctx.output_root / "final" / "evaluation.json").read_text(encoding="utf-8"))
    assert metadata["geometry"]["faces"] > 0
    assert metadata["geometry"]["components"] >= 1
    assert evaluation["object_isolation"]["component_count"] >= 1


def test_weld_vertices_preserves_geometry_and_uv_seams() -> None:
    from obj3d.export.mesh import weld_vertices

    box = trimesh.creation.box()
    positions = np.asarray(box.vertices)[np.asarray(box.faces)].reshape(-1, 3)
    faces = np.arange(len(positions)).reshape(-1, 3)
    unindexed = trimesh.Trimesh(vertices=positions, faces=faces, process=False)

    welded, info = weld_vertices(unindexed)
    assert info is not None
    assert info["key"] == "position"
    assert info["vertices_after"] == len(box.vertices)
    assert info["vertices_before"] == len(positions)
    assert len(welded.faces) == len(box.faces)
    assert np.allclose(np.sort(welded.bounds, axis=0), np.sort(box.bounds, axis=0))

    # Duplicate positions with different UVs form a real seam and must stay split.
    seam_positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
         [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    seam_uv = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [0.0, 1.0]]
    )
    textured = trimesh.Trimesh(
        vertices=seam_positions, faces=np.array([[0, 1, 2], [3, 4, 5]]), process=False
    )
    textured.visual = trimesh.visual.TextureVisuals(uv=seam_uv)
    welded_uv, info_uv = weld_vertices(textured)
    assert info_uv is not None and info_uv["key"] == "position+uv"
    # 6 vertices, 3 shared positions -> position-only would give 3; the seam keeps 4.
    assert info_uv["vertices_after"] == 4
    assert len(welded_uv.vertices) == 4


def test_export_evaluation_labels_export_runtime(cube_ply, ctx_factory) -> None:
    """An export pass timing must never be presented as the pipeline total."""
    ctx = ctx_factory()
    _export(ctx, cube_ply)
    evaluation = json.loads((ctx.output_root / "final" / "evaluation.json").read_text(encoding="utf-8"))
    performance = evaluation["performance"]
    assert "export_runtime_s" in performance
    assert "stage_runtime_s" not in performance
    assert "pipeline_total_runtime_s" in performance
    assert performance["pipeline_total_is_export_only"] is True
    assert performance["pipeline_total_runtime_s"] == performance["export_runtime_s"]
    assert performance["pipeline_total_note"]


def test_pipeline_runtime_sums_the_real_stage_stats_locations(tmp_path) -> None:
    from obj3d.export.stage import _pipeline_runtime

    (tmp_path / "datasets").mkdir(parents=True)
    (tmp_path / "masks").mkdir(parents=True)
    (tmp_path / "datasets" / "stats.json").write_text(
        json.dumps({"stage": "ingest", "runtime_s": 10.5}), encoding="utf-8"
    )
    (tmp_path / "masks" / "stats.json").write_text(
        json.dumps({"stage": "segment", "runtime_s": 4.5}), encoding="utf-8"
    )
    total, per_stage, flags = _pipeline_runtime(tmp_path)
    assert total == 15.0
    assert per_stage == {"ingest": 10.5, "segment": 4.5}
    assert flags["ingest"] == {"reused": False, "skipped": False}


def test_pipeline_runtime_includes_identity_and_excludes_reused_stages(tmp_path) -> None:
    """F6: a reused 0.16 s cameras stage must not stand in for the unmeasured SfM time."""
    from obj3d.export.stage import _pipeline_runtime

    for sub in ("detections", "cameras", "isolate"):
        (tmp_path / sub).mkdir(parents=True)
    (tmp_path / "detections" / "stats_identity.json").write_text(
        json.dumps({"stage": "identity", "runtime_s": 120.0, "counters": {}}), encoding="utf-8"
    )
    (tmp_path / "detections" / "stats_identity_recheck.json").write_text(
        json.dumps({"stage": "identity_recheck", "runtime_s": 5.0, "counters": {}}), encoding="utf-8"
    )
    (tmp_path / "cameras" / "stats.json").write_text(
        json.dumps({"stage": "cameras", "runtime_s": 0.16, "counters": {"reused": True}}),
        encoding="utf-8",
    )
    (tmp_path / "isolate" / "stats.json").write_text(
        json.dumps({"stage": "isolate", "runtime_s": 10.0, "counters": {}}), encoding="utf-8"
    )
    total, per_stage, flags = _pipeline_runtime(tmp_path)
    assert per_stage["identity"] == 120.0
    assert per_stage["identity_recheck"] == 5.0
    assert per_stage["cameras"] == 0.16  # recorded, but...
    assert flags["cameras"]["reused"] is True
    assert total == 135.0  # ...excluded from the measured total (120 + 5 + 10)


def test_git_commit_returns_null_and_reason_outside_a_checkout(tmp_path) -> None:
    from obj3d.export.stage import _git_commit

    commit, error, repository = _git_commit(tmp_path)
    assert commit is None
    assert error and "pyproject.toml" in error
    assert repository is None


def test_export_metadata_points_at_the_pipeline_checkout(cube_ply, ctx_factory) -> None:
    ctx = ctx_factory()
    _export(ctx, cube_ply)
    metadata = json.loads((ctx.output_root / "final" / "metadata.json").read_text(encoding="utf-8"))
    method = metadata["method"]
    assert method["code_commit_source"] == "git rev-parse --short=12 HEAD in the pipeline checkout"
    assert "code_commit_error" in method
    assert "code_commit_repository" in method
    if method["code_commit"] is not None:
        assert method["code_commit_error"] is None
        assert method["code_commit_repository"]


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
    with pytest.raises(StageError, match="from-reconstruction"):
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


def test_export_from_reconstruction_labels_pre_isolation(cube_ply, ctx_factory) -> None:
    """F1 provenance: mesh.ply is pre-isolation and must say so."""
    ctx = ctx_factory()
    recon = ctx.output_root / "reconstructions" / "photogrammetry"
    recon.mkdir(parents=True)
    (recon / "mesh.ply").write_bytes(cube_ply.read_bytes())
    ctx.config.data["export"].pop("source_mesh", None)
    ctx.config.data["export"]["source"] = "reconstruction"

    run(ctx.config, ctx)
    metadata = json.loads((ctx.output_root / "final" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["geometry"]["after_isolation"] is False
    # delivered provenance is output-relative, never the absolute checkout path (F5)
    assert metadata["geometry"]["source"] == "reconstructions/photogrammetry/mesh.ply"
    assert metadata["geometry"]["source_kind"] == "photogrammetry:mesh"
    assert metadata["method"]["pipeline"] == "photogrammetry_pre_isolation"
    assert any("isolation has not run" in w for w in metadata["warnings"])
    assert metadata["isolation"] is None


def test_export_from_reconstruction_prefers_isolated_mesh(cube_ply, ctx_factory) -> None:
    import hashlib

    ctx = ctx_factory()
    recon = ctx.output_root / "reconstructions" / "photogrammetry"
    recon.mkdir(parents=True)
    mesh_bytes = cube_ply.read_bytes()
    (recon / "mesh.ply").write_bytes(mesh_bytes)
    (recon / "isolated_mesh.ply").write_bytes(mesh_bytes)
    # F4: after_isolation follows the resolved artefact. An isolate run that kept every face
    # still produced a post-isolation artefact; ``filtered`` is recorded separately.
    isolate = ctx.output_root / "isolate"
    isolate.mkdir(parents=True)
    (isolate / "report.json").write_text(
        json.dumps(
            {
                "filtered": False,
                "method": "test",
                "source": {
                    "mesh": str(recon / "mesh.ply"),
                    "sha256": hashlib.sha256(mesh_bytes).hexdigest(),
                },
                "faces": {"in": 12, "out": 12},
            }
        ),
        encoding="utf-8",
    )
    ctx.config.data["export"].pop("source_mesh", None)
    ctx.config.data["export"]["source"] = "reconstruction"

    run(ctx.config, ctx)
    metadata = json.loads((ctx.output_root / "final" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["geometry"]["after_isolation"] is True
    assert metadata["geometry"]["isolation_filtered"] is False
    assert metadata["geometry"]["source"] == "reconstructions/photogrammetry/isolated_mesh.ply"
    assert metadata["geometry"]["source_kind"] == "photogrammetry:isolated_mesh"
    assert metadata["method"]["pipeline"] == "photogrammetry_isolated"
    assert not any("isolation has not run" in w for w in metadata["warnings"])


def test_export_rejects_a_stale_isolate_report(cube_ply, ctx_factory) -> None:
    """F5: an isolated artefact whose report no longer matches its source must not ship."""
    from obj3d.errors import StageError

    ctx = ctx_factory()
    recon = ctx.output_root / "reconstructions" / "photogrammetry"
    recon.mkdir(parents=True)
    mesh_bytes = cube_ply.read_bytes()
    (recon / "mesh.ply").write_bytes(mesh_bytes)
    (recon / "isolated_mesh.ply").write_bytes(mesh_bytes)
    isolate = ctx.output_root / "isolate"
    isolate.mkdir(parents=True)
    (isolate / "report.json").write_text(
        json.dumps(
            {
                "filtered": False,
                "method": "test",
                "source": {"mesh": str(recon / "mesh.ply"), "sha256": "0" * 64},
                "faces": {"in": 12, "out": 12},
            }
        ),
        encoding="utf-8",
    )
    ctx.config.data["export"].pop("source_mesh", None)
    ctx.config.data["export"]["source"] = "reconstruction"
    with pytest.raises(StageError, match="does not match the exported artefact"):
        run(ctx.config, ctx)


def test_export_missing_reconstruction_artefact_keeps_final_untouched(ctx_factory) -> None:
    from obj3d.errors import StageError

    ctx = ctx_factory()
    ctx.config.data["export"].pop("source_mesh", None)
    ctx.config.data["export"]["source"] = "reconstruction"
    final = ctx.output_root / "final"
    final.mkdir(parents=True)
    sentinel = final / "sentinel.txt"
    sentinel.write_text("previous run", encoding="utf-8")

    with pytest.raises(StageError, match="no reconstruction mesh"):
        run(ctx.config, ctx)
    assert sentinel.is_file() and sentinel.read_text(encoding="utf-8") == "previous run"
    assert not (final / "object.glb").exists()


def test_export_from_reconstruction_via_cli(cube_ply, tmp_path) -> None:
    from typer.testing import CliRunner

    from obj3d.cli import app
    from obj3d.config import load_config
    from obj3d.context import RunContext

    out = tmp_path / "out"
    cfg = load_config(use_local=False)
    ctx = RunContext.create(cfg, output_root=out)
    recon = out / "reconstructions" / "photogrammetry"
    recon.mkdir(parents=True)
    (recon / "mesh.ply").write_bytes(cube_ply.read_bytes())

    result = CliRunner().invoke(app, ["export", "--from-reconstruction", "--output", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "final" / "object.glb").is_file()


def test_estimate_up_is_deterministic() -> None:
    slab = trimesh.creation.box(extents=(10.0, 10.0, 0.2))
    a = estimate_up(slab, seed=0)
    b = estimate_up(slab, seed=0)
    assert a == b


def test_texture_coverage_reports_nondegenerate_faces_not_only_vertices() -> None:
    """F9: a collapsed UV triangle must lower the non-degenerate face fraction."""
    from obj3d.export.stage import _texture_coverage

    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0]], dtype=float
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    uv = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv)
    detail = _texture_coverage(mesh, texture=object())
    assert detail is not None
    assert detail["uv_inside_fraction"] == 1.0
    assert detail["degenerate_uv_faces"] == 1
    assert detail["nondegenerate_uv_face_fraction"] == pytest.approx(0.5, abs=1e-4)
    assert detail["atlas_utilisation"] is not None
    assert "proxy" in detail["method"]


def test_object_closed_ply_is_the_geometry_only_verification_artefact(cube_obj, ctx_factory) -> None:
    """A textured GLB can report is_watertight=false at UV seams; object_closed.ply is the check."""
    ctx = ctx_factory()
    _export(ctx, cube_obj)
    final = ctx.output_root / "final"
    closed = final / "object_closed.ply"
    assert closed.is_file() and closed.stat().st_size > 0

    loaded = trimesh.load(str(closed), force="mesh", process=False)
    assert loaded.visual.kind != "texture"
    assert loaded.is_watertight is True
    assert len(loaded.faces) == 12

    metadata = json.loads((final / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["geometry"]["verification_ply"] == "object_closed.ply"
    assert metadata["geometry"]["watertight"] is True
    assert metadata["geometry"]["is_watertight"] is True
    assert metadata["geometry"]["boundary_edges"] == 0
    assert metadata["mesh"]["verification_artefact"]["path"] == "object_closed.ply"
    assert metadata["mesh"]["quality"]["watertight"] is True
    assert metadata["mesh"]["hole_fill"]["applied"] is False


def test_geometry_only_welds_uv_and_normal_seams() -> None:
    from obj3d.export.stage import _geometry_only

    box = trimesh.creation.box()
    positions = np.asarray(box.vertices)[np.asarray(box.faces)].reshape(-1, 3)
    soup = trimesh.Trimesh(
        vertices=positions,
        faces=np.arange(len(positions)).reshape(-1, 3),
        process=False,
    )
    assert soup.is_watertight is False  # every triangle owns its vertices
    welded = _geometry_only(soup)
    assert welded.is_watertight is True
    assert len(welded.faces) == len(box.faces)
    assert len(welded.vertices) == len(box.vertices)
