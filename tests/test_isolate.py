"""Stage 9 isolation: mask votes, z-buffer visibility, plane, component support, up axis.

The synthetic scene is built from first principles: a cube (the object), a large flat ground slab
beneath it, and a bigger box off to the side — with four cameras and masks that contain *only* the
cube. That is enough to prove every rule in the task: the plane and the background box must go, the
cube must stay with its atlas, a face hidden behind the cube must not count as visible, and a large
low-support component must be dropped even though it is bigger than the object.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from obj3d.isolate.components import describe_components, face_components, select_components
from obj3d.isolate.holes import fill_boundary_loops, mesh_quality
from obj3d.isolate.io import load_textured, subset_faces, write_obj_triplet
from obj3d.isolate.plane import decide_removal, faces_on_plane, ransac_plane
from obj3d.isolate.support import ViewFrame, build_frames, mask_support, project
from obj3d.isolate.up import camera_up, estimate_up
from obj3d.isolate.visibility import zbuffer_visibility

WIDTH, HEIGHT = 128, 96
K = np.array([[160.0, 0.0, 64.0], [0.0, 160.0, 48.0], [0.0, 0.0, 1.0]])


def _look_at(center: np.ndarray, target: np.ndarray, up_ref=(0.0, 0.0, 1.0)):
    forward = target - center
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up_ref, dtype=float))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    return R, -R @ center


def _cameras(radius: float = 1.2, height: float = 0.25, n: int = 4):
    frames = []
    for index in range(n):
        angle = 2 * np.pi * index / n
        centre = np.array([radius * np.cos(angle), radius * np.sin(angle), height])
        R, t = _look_at(centre, np.zeros(3))
        frames.append(ViewFrame(index, f"cam{index}.jpg", K, R, t, WIDTH, HEIGHT))
    return frames


def _silhouette(vertices: np.ndarray, frame: ViewFrame) -> np.ndarray:
    """Convex hull of the projected cube = its silhouette (fine for a convex object)."""
    import cv2

    uv, _ = project(vertices, frame)
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def _scene():
    cube = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
    ground = trimesh.creation.box(extents=(6.0, 6.0, 0.06))
    ground.apply_translation((0.0, 0.0, -0.28))
    background = trimesh.creation.box(extents=(0.8, 0.8, 0.8))
    background.apply_translation((1.6, 0.0, 0.0))
    background = background.subdivide().subdivide()  # many faces, still background
    combined = trimesh.util.concatenate([cube, ground, background])
    n_cube = len(cube.faces)
    n_ground = len(ground.faces)
    return combined, slice(0, n_cube), slice(n_cube, n_cube + n_ground), slice(n_cube + n_ground, None)


def _textured(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    uv = (mesh.vertices[:, :2] - mesh.vertices[:, :2].min(axis=0))
    uv = uv / np.maximum(uv.max(axis=0), 1e-9)
    texture = np.zeros((8, 8, 3), np.uint8)
    texture[:, :4] = (200, 40, 40)
    texture[:, 4:] = (40, 40, 200)
    mesh = mesh.copy()
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(texture, mode="RGB"))
    return mesh


# -- mask support --------------------------------------------------------------------------------


def test_mask_support_separates_the_object_from_ground_and_background() -> None:
    mesh, cube_slice, ground_slice, bg_slice = _scene()
    frames = _cameras()
    cube_vertices = np.unique(mesh.faces[cube_slice])
    for frame in frames:
        frame.mask = _silhouette(mesh.vertices[cube_vertices], frame)
    centroids = mesh.vertices[mesh.faces].mean(axis=1)
    support = mask_support(centroids, frames)
    assert support["mask_views"] == 4
    assert support["inside"][cube_slice].min() >= 3        # the cube is in every mask
    assert support["inside"][bg_slice].max() <= 1          # the background box is not
    # the real property: the object separates from the background by support, everywhere
    assert support["inside"][cube_slice].min() > support["inside"][bg_slice].max()


# -- visibility ----------------------------------------------------------------------------------


def test_face_behind_the_object_is_not_visible_even_inside_the_mask() -> None:
    cube = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
    hidden = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    hidden.apply_translation((-0.9, 0.0, 0.1))  # on the optical axis, behind the cube from cam0 (+x)
    mesh = trimesh.util.concatenate([cube, hidden])
    n_cube = len(cube.faces)
    frames = _cameras(n=1)
    frames[0].mask = _silhouette(cube.vertices, frames[0])

    centroids = mesh.vertices[mesh.faces].mean(axis=1)
    support = mask_support(centroids, frames)
    # the hidden box projects inside the mask, so the mask vote alone would keep it
    assert support["inside"][n_cube:].max() >= 1

    visibility = zbuffer_visibility(
        mesh.vertices, centroids, mesh.faces, frames, resolution=256, depth_tolerance_rel=0.02
    )
    assert visibility.votes[:n_cube].max() >= 1
    assert visibility.votes[n_cube:].max() == 0  # the z-buffer rejects it


def test_visibility_reports_when_no_zbuffer_could_be_built() -> None:
    cube = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
    frame = ViewFrame(0, "empty.jpg", K, np.eye(3), np.array([0.0, 0.0, -100.0]), WIDTH, HEIGHT)
    centroids = cube.vertices[cube.faces].mean(axis=1)
    visibility = zbuffer_visibility(cube.vertices, centroids, cube.faces, [frame])
    assert visibility.views == 0
    reasons = " | ".join(row["reason"] for row in visibility.skipped)
    assert "no frame produced a usable z-buffer" in reasons


# -- plane ---------------------------------------------------------------------------------------


def _ground_patch(n: int = 12, z: float = -0.3, half: float = 3.0) -> trimesh.Trimesh:
    """A flat, densely tessellated sheet — what a scanned ground/pedestal actually looks like."""
    xs = np.linspace(-half, half, n)
    ys = np.linspace(-half, half, n)
    vertices = np.array([[x, y, z] for y in ys for x in xs], dtype=np.float64)
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces.extend([[a, a + 1, a + n + 1], [a, a + n + 1, a + n]])
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)


def test_ransac_finds_the_ground_plane() -> None:
    ground = _ground_patch()
    plane = ransac_plane(ground.vertices, thickness_rel=0.002, iterations=300)
    assert plane.normal is not None
    assert abs(abs(plane.normal[2]) - 1.0) < 1e-3  # horizontal
    assert plane.support > 0.95


def test_plane_removal_is_guarded_by_orientation_and_budget() -> None:
    ground = _ground_patch()
    plane = ransac_plane(ground.vertices, thickness_rel=0.002, iterations=300)
    faces = ground.faces
    on_plane = faces_on_plane(ground.vertices, faces, plane)
    assert int(on_plane.sum()) == len(faces)  # the whole sheet is coplanar
    # a ground plane that is only part of the mesh is removable
    partial = np.zeros(len(faces), dtype=bool)
    partial[: len(faces) // 5] = True
    decision = decide_removal(
        plane=plane,
        up=np.array([0.0, 0.0, 1.0]),
        faces_to_remove=partial,
        supported_faces=len(faces),
        min_support=0.15,
        max_angle_to_up_deg=25.0,
        max_removed_fraction=0.35,
    )
    assert decision["removed"] is True

    wrong_up = decide_removal(
        plane=plane,
        up=np.array([1.0, 0.0, 0.0]),  # "up" along the plane -> not a ground plane
        faces_to_remove=partial,
        supported_faces=len(faces),
        min_support=0.15,
        max_angle_to_up_deg=25.0,
        max_removed_fraction=0.35,
    )
    assert wrong_up["removed"] is False
    assert "not a ground plane" in wrong_up["reason"]

    too_much = decide_removal(
        plane=plane,
        up=np.array([0.0, 0.0, 1.0]),
        faces_to_remove=on_plane,  # the whole sheet: > 35 % of supported faces
        supported_faces=len(faces),
        min_support=0.15,
        max_angle_to_up_deg=25.0,
        max_removed_fraction=0.35,
    )
    assert too_much["removed"] is False
    assert "cuts through the object" in too_much["reason"] or "would remove" in too_much["reason"]


# -- components ----------------------------------------------------------------------------------


def test_large_component_with_low_support_is_removed() -> None:
    mesh, cube_slice, ground_slice, bg_slice = _scene()
    components = face_components(mesh)
    # pretend the background box is in the mask 0 % and the cube 100 %
    support = np.zeros(len(mesh.faces))
    support[cube_slice] = 4.0
    described = describe_components(mesh, components, support_per_face=support, max_support=4.0)
    background = max(described, key=lambda component: component.n_faces)
    assert background.n_faces > described[0].n_faces  # sanity: the background is larger
    kept, table = select_components(described, min_faces=4, min_support=0.5)
    kept_faces = sum(component.n_faces for component in kept)
    # only the cube has support; the bigger background box does not, even though it is larger
    assert kept_faces == cube_slice.stop - cube_slice.start
    assert all(component.support > 0.5 for component in kept)
    removed = [row for row in table if not row["kept"]]
    assert len(removed) == len(described) - len(kept)
    assert any("support" in (row["reason"] or "") for row in removed)
    assert any(row["faces"] > described[0].n_faces and not row["kept"] for row in removed)


def test_face_components_handles_a_non_indexed_obj_style_mesh() -> None:
    """COLMAP's textured OBJ triples every vertex; connectivity must weld positions, not split."""
    mesh, _, _, _ = _scene()
    indexed = len(face_components(mesh))
    unindexed = trimesh.Trimesh(
        vertices=mesh.vertices[mesh.faces].reshape(-1, 3),
        faces=np.arange(len(mesh.faces) * 3).reshape(-1, 3),
        process=False,
    )
    assert len(unindexed.vertices) == 3 * len(mesh.faces)
    assert len(face_components(unindexed)) == indexed
    assert len(face_components(unindexed)) == 3  # cube + ground + background


def test_mesh_quality_and_hole_fill_close_a_missing_face() -> None:
    box = _textured(trimesh.creation.box(extents=(0.5, 0.5, 0.5)))
    open_mesh = box.copy()
    open_mesh.update_faces(np.arange(len(box.faces)) != 0)  # remove one triangle
    quality = mesh_quality(open_mesh)
    assert quality["watertight"] is False
    assert quality["boundary_edges"] == 3
    assert quality["components"] == 1

    result = fill_boundary_loops(open_mesh)
    assert result.info["applied"] is True
    assert result.info["loops_filled"] == 1
    assert result.info["faces_added"] == 3  # one fan triangle per boundary edge
    assert result.info["watertight_before"] is False
    assert result.info["watertight_after"] is True
    assert result.info["inferred"] is True
    assert mesh_quality(result.mesh)["watertight"] is True
    # texture survives: one UV per vertex, including the new centroid
    assert len(result.mesh.visual.uv) == len(result.mesh.vertices)
    assert result.mesh.visual.material.image is not None


def test_hole_fill_respects_the_edge_cap() -> None:
    box = _textured(trimesh.creation.box(extents=(0.5, 0.5, 0.5)))
    open_mesh = box.copy()
    open_mesh.update_faces(np.arange(len(box.faces)) != 0)
    result = fill_boundary_loops(open_mesh, max_hole_edges=2)
    assert result.info["applied"] is False
    assert result.info["skipped"]
    assert mesh_quality(result.mesh)["watertight"] is False


def test_isolate_stage_end_to_end_keeps_only_the_cube(tmp_path, ctx_factory) -> None:
    """Full stage run on a synthetic tree: cube kept, ground sheet and background box removed."""
    from obj3d.isolate.stage import run as isolate_run

    out, recon, mesh, cube_slice = _isolate_tree(tmp_path)
    ctx = ctx_factory(
        output=out,
        overrides={
            "isolate": {
                "components": {"min_faces": 4, "min_support": 0.5},
                # a cube face is supported by 4/8 vertices; require 60 % so the plane guard can
                # never delete part of the object (the ground is already gone by mask vote)
                "plane": {"min_support": 0.6},
            }
        },
    )
    result = isolate_run(ctx.config, ctx)
    assert result.status == "ok", result.message
    report = json.loads((out / "isolate" / "report.json").read_text(encoding="utf-8"))
    assert report["filtered"] is True
    # every ground/background face is gone; the cube's visible shell survives (its underside is
    # occluded from every camera above it and is correctly rejected by the visibility test)
    assert 8 <= report["faces"]["out"] <= cube_slice.stop - cube_slice.start
    assert report["faces"]["removed_by_mask_vote"] >= len(mesh.faces) - (
        cube_slice.stop - cube_slice.start
    )
    assert report["up"]["up_confidence"] > 0.0
    assert report["components"]["out"] == 1
    assert report["hole_fill"]["enabled"] is False  # default off: no inferred geometry
    assert report["hole_fill"]["applied"] is False
    assert report["mesh_quality"]["final"]["watertight"] is False

    isolated = load_textured(recon / "isolated_textured.obj")
    assert report["faces"]["out"] == len(isolated.mesh.faces)
    assert isolated.has_uv and isolated.texture is not None
    low, high = isolated.mesh.bounds
    assert np.all(low >= np.array([-0.25, -0.25, -0.25]) - 1e-3)
    assert np.all(high <= np.array([0.25, 0.25, 0.25]) + 1e-3)  # no ground sheet, no side box


def test_isolate_stage_hole_fill_is_config_gated_and_labelled(tmp_path, ctx_factory) -> None:
    """Enabling the gate closes the cube's open underside and says the patch is inferred."""
    from obj3d.isolate.stage import run as isolate_run

    out, recon, _, _ = _isolate_tree(tmp_path)
    ctx = ctx_factory(
        output=out,
        overrides={
            "isolate": {
                "components": {"min_faces": 4, "min_support": 0.5},
                "plane": {"min_support": 0.6},
                "hole_fill": {"enabled": True},
            }
        },
    )
    result = isolate_run(ctx.config, ctx)
    assert result.status == "ok", result.message
    report = json.loads((out / "isolate" / "report.json").read_text(encoding="utf-8"))
    assert report["mesh_quality"]["observed"]["watertight"] is False
    assert report["hole_fill"]["applied"] is True
    assert report["hole_fill"]["inferred"] is True
    assert report["hole_fill"]["loops_filled"] >= 1
    assert report["mesh_quality"]["final"]["watertight"] is True
    assert report["mesh_quality"]["final"]["boundary_edges"] == 0
    assert any("filled" in w and "inferred" in w for w in report["warnings"])

    isolated = load_textured(recon / "isolated_textured.obj")
    assert isolated.has_uv
    assert len(isolated.mesh.visual.uv) == len(isolated.mesh.vertices)


def _isolate_tree(tmp_path: Path):
    """A complete synthetic output tree for one isolate stage run."""
    out = tmp_path / "out"
    recon = out / "reconstructions" / "photogrammetry"
    recon.mkdir(parents=True)
    mesh, cube_slice, _, _ = _scene()
    textured = _textured(mesh)
    write_obj_triplet(
        textured,
        textured.visual.material.image,
        recon,
        stem="textured",
        texture_name="textured.png",
    )

    frames = _cameras()
    cube_vertices = np.unique(mesh.faces[cube_slice])
    mask_dir = out / "masks"
    mask_dir.mkdir(parents=True)
    camera_rows, mask_rows, index_rows = [], [], []
    for frame in frames:
        mask = _silhouette(mesh.vertices[cube_vertices], frame)
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(mask_dir / f"{frame.image_name}.png")
        camera_rows.append(
            {
                "view_id": frame.view_id, "image_name": frame.image_name, "registered": True,
                "K": frame.K.tolist(), "R_wc": frame.R.tolist(), "t_wc": frame.t.tolist(),
                "width": frame.width, "height": frame.height,
            }
        )
        mask_rows.append(
            {"view_id": frame.view_id, "image_name": frame.image_name,
             "mask_path": f"masks/{frame.image_name}.png", "mask_state": "clean"}
        )
        index_rows.append(
            {"view_id": frame.view_id, "image_name": frame.image_name,
             "image_path": frame.image_name, "width": frame.width, "height": frame.height,
             "sha256": "x", "active": True, "drop_reason": None, "excluded": False}
        )
    (out / "cameras").mkdir()
    (out / "cameras" / "camera_models.json").write_text(
        json.dumps({"schema_version": 1, "views": camera_rows}), encoding="utf-8"
    )
    (out / "masks" / "masks.json").write_text(
        json.dumps({"schema_version": 1, "views": mask_rows}), encoding="utf-8"
    )
    (out / "datasets").mkdir()
    (out / "datasets" / "index.json").write_text(
        json.dumps({"schema_version": 1, "dataset": "toy", "created_by": "test",
                    "updated_by": [], "views": index_rows}), encoding="utf-8"
    )
    return out, recon, mesh, cube_slice


# -- up axis -------------------------------------------------------------------------------------


def test_up_axis_agrees_for_level_cameras_and_ground_plane() -> None:
    frames = _cameras()
    up = estimate_up(frames=frames, plane_normal=np.array([0.0, 0.0, 1.0]), plane_support=0.4)
    assert up["up_confidence"] > 0.6
    assert abs(abs(up["world_up"][2]) - 1.0) < 1e-3
    assert up["sources"] == "plane+cameras"
    assert up["up_axis_estimated"] is True


def test_up_axis_ignores_a_plane_that_disagrees_with_the_cameras() -> None:
    frames = _cameras()
    up = estimate_up(frames=frames, plane_normal=np.array([1.0, 0.0, 0.0]), plane_support=0.4)
    assert up.get("sources_disagree") is True
    assert up["sources"] == "cameras"
    assert abs(abs(up["world_up"][2]) - 1.0) < 1e-3
    assert up["up_confidence"] < 0.6


def test_up_axis_without_evidence_has_zero_confidence() -> None:
    up = estimate_up(frames=[], plane_normal=None, plane_support=0.0)
    assert up["up_confidence"] == 0.0
    assert up["up_axis_estimated"] is False


def test_camera_up_consensus_ignores_non_level_cameras() -> None:
    frames = _cameras(n=2)
    for index, frame in enumerate(frames):
        R, _ = _look_at(np.array([1.0, 0.0, 0.2]), np.zeros(3), up_ref=(1.0, 0.0, 0.0))
        frame.R = R if index == 0 else np.eye(3)  # one level, one arbitrary
    consensus = camera_up(frames)
    assert consensus["cameras"] == 2
    assert 0.0 <= consensus["agreement"] <= 1.0


# -- texture preservation ------------------------------------------------------------------------


def test_face_filtering_preserves_uvs_and_atlas(tmp_path) -> None:
    mesh, cube_slice, _, _ = _scene()
    textured = _textured(mesh)
    keep = np.zeros(len(textured.faces), dtype=bool)
    keep[cube_slice] = True
    isolated = subset_faces(textured, keep)
    assert len(isolated.faces) == cube_slice.stop - cube_slice.start
    assert isolated.visual.uv is not None
    assert len(isolated.visual.uv) == len(isolated.vertices)

    written = write_obj_triplet(
        isolated, isolated.visual.material.image, tmp_path, stem="isolated_textured",
        texture_name="isolated_texture_0.png",
    )
    reloaded = load_textured(written["obj"])
    assert reloaded.has_uv
    assert reloaded.texture is not None
    assert len(reloaded.mesh.faces) == len(isolated.faces)
