"""Stage 9 — isolation (ARCHITECTURE.md §2 row 9, review F4).

Keeps only the target object's surface and writes the artefacts export consumes:

    isolated_textured.obj + .mtl + .png   (atlas and UVs preserved)
    isolated_mesh.ply                     (geometry of the same faces)
    output/isolate/report.json            (every decision, with evidence)

A face survives only when **all** of these hold:

1. mask support — it projects inside the object mask in ≥ ``mask_vote.min_views`` views;
2. visibility — it is the nearest surface in ≥ ``visibility.min_views`` views (coarse z-buffer);
3. not on the removed ground/pedestal plane;
4. its connected component has enough mask support and faces.

Nothing is removed silently: every stage's face count and reason is in the report, and
``filtered`` is true only when the output really has fewer faces than the input.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from ..config import Config
from ..context import RunContext
from ..contracts import StageResult
from ..errors import StageError
from ..io.atomic import atomic_write_json, read_json
from ..io.index import Index
from ..profiling.meter import Meter
from ..profiling.stats import build_stats, utc_now, write_stats
from .components import describe_components, face_components, select_components
from .holes import fill_boundary_loops, mesh_quality
from .io import bounds, load_textured, subset_faces, write_obj_triplet, write_ply
from .plane import decide_removal, faces_on_plane, orient_towards, ransac_plane
from .support import ViewFrame, build_frames, mask_support
from .up import camera_up, estimate_up
from .visibility import keep_mask as visibility_keep
from .visibility import zbuffer_visibility

STAGE = "isolate"


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _percentiles(values: np.ndarray) -> dict[str, float]:
    if len(values) == 0:  # pragma: no cover - defensive
        return {}
    return {
        f"p{int(q)}": round(float(np.percentile(values, q)), 4) for q in (5, 25, 50, 75, 95)
    }


def _resolve_mesh(cfg: Config, ctx: RunContext) -> tuple[Path, str]:
    explicit = cfg.get("isolate.mesh")
    if explicit:
        path = Path(str(explicit))
        return (path if path.is_absolute() else (Path.cwd() / path).resolve()), "explicit"
    backend = str(cfg.get("isolate.backend") or cfg.get("reconstruction.backend") or "photogrammetry")
    root = ctx.out("reconstructions", backend)
    for candidate, label in (
        (root / "textured.obj", "textured_obj"),
        (root / "mesh.ply", "mesh_ply"),
    ):
        if candidate.is_file():
            return candidate, label
    raise StageError(
        f"no reconstruction mesh in {root} (looked for textured.obj, then mesh.ply); "
        "run `obj3d reconstruct` first"
    )


def run(cfg: Config, ctx: RunContext, *, force: bool = False) -> StageResult:
    section = dict(ctx.section(STAGE))
    if not bool(section.get("enabled", True)):
        return StageResult(stage=STAGE, status="skipped", message="isolate.enabled=false")

    index = ctx.load_index()
    excluded = set(ctx.resolve_exclusions(index))
    mesh_path, mesh_kind = _resolve_mesh(cfg, ctx)
    loaded = load_textured(mesh_path)
    mesh = loaded.mesh
    if len(mesh.faces) == 0:
        raise StageError(f"{mesh_path} contains no faces")

    camera_models = read_json(ctx.out("cameras", "camera_models.json"))
    masks = read_json(ctx.out("masks", "masks.json"))
    frames = build_frames(
        camera_models=camera_models, masks=masks, mask_dir=ctx.out("masks"), excluded=excluded
    )
    mask_frames = [frame for frame in frames if frame.has_mask]
    if not mask_frames:
        raise StageError(
            "no usable masks for any registered view; isolation cannot run without them"
        )

    backend_name = str(cfg.get("isolate.backend") or cfg.get("reconstruction.backend") or "photogrammetry")
    out_root = ctx.out("reconstructions", backend_name)
    stage_dir = ctx.ensure("isolate")
    report_path = stage_dir / "report.json"

    meter = Meter().start()
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    centroids = vertices[faces].mean(axis=1)

    # 1. mask support -------------------------------------------------------------
    vote_cfg = dict(section.get("mask_vote") or {})
    min_votes = int(vote_cfg.get("min_views", 2))
    support = mask_support(centroids, mask_frames)
    mask_ok = support["inside"] >= min_votes

    # 2. visibility (F4) ----------------------------------------------------------
    vis_cfg = dict(section.get("visibility") or {})
    visibility = None
    if bool(vis_cfg.get("enabled", True)):
        visibility = zbuffer_visibility(
            vertices,
            centroids,
            faces,
            frames,
            resolution=int(vis_cfg.get("resolution", 480)),
            depth_tolerance_rel=float(vis_cfg.get("depth_tolerance_rel", 0.02)),
            min_views=int(vis_cfg.get("min_views", 1)),
        )
        visible_ok = visibility_keep(visibility, min_views=int(vis_cfg.get("min_views", 1)))
    else:  # pragma: no cover - config escape hatch, recorded
        visible_ok = np.ones(len(faces), dtype=bool)

    # 3. plane removal ------------------------------------------------------------
    up_cfg = dict(section.get("up") or {})
    camera_estimate = camera_up(frames)
    plane_cfg = dict(section.get("plane") or {})
    plane = None
    supported_faces = mask_ok & visible_ok
    if not bool(plane_cfg.get("enabled", True)):
        plane_decision: dict[str, Any] = {"removed": False, "reason": "plane.enabled=false"}
    elif int(supported_faces.sum()) < 12:
        plane_decision = {
            "removed": False,
            "reason": f"only {int(supported_faces.sum())} supported faces; need >= 12 for a plane",
        }
    else:
        plane_decision = {"removed": False, "reason": None}
    plane_faces = np.zeros(len(faces), dtype=bool)
    if bool(plane_cfg.get("enabled", True)) and supported_faces.sum() >= 12:
        points = vertices[np.unique(faces[supported_faces])]
        plane = ransac_plane(
            points,
            iterations=int(plane_cfg.get("iterations", 500)),
            thickness_rel=float(plane_cfg.get("thickness_rel", 0.01)),
            seed=int(cfg.get("run.seed", 0)),
        )
        if plane.normal is not None:
            plane.normal = orient_towards(plane.normal, vertices.mean(axis=0))
        candidate = faces_on_plane(vertices, faces, plane) & supported_faces
        plane_decision = decide_removal(
            plane=plane,
            up=camera_estimate["world_up"],
            faces_to_remove=candidate,
            supported_faces=int(supported_faces.sum()),
            min_support=float(plane_cfg.get("min_support", 0.15)),
            max_angle_to_up_deg=float(plane_cfg.get("max_angle_to_up_deg", 25.0)),
            max_removed_fraction=float(plane_cfg.get("max_removed_fraction", 0.35)),
        )
        if plane_decision["removed"]:
            plane_faces = candidate

    # 4. components by mask support ----------------------------------------------
    keep = mask_ok & visible_ok & ~plane_faces
    if keep.sum() == 0:
        raise StageError(
            "isolation removed every face",
            detail=f"mask votes >= {min_votes}: {int(mask_ok.sum())}, visible: "
            f"{int(visible_ok.sum())}, plane: {int(plane_faces.sum())}",
        )
    kept_submesh = subset_faces(mesh, keep)
    components = face_components(kept_submesh)
    support_per_face = support["inside"].astype(np.float64)
    described = describe_components(
        kept_submesh,
        components,
        support_per_face=support_per_face[keep],
        max_support=float(len(mask_frames)),
    )
    comp_cfg = dict(section.get("components") or {})
    selected, component_table = select_components(
        described,
        min_faces=int(comp_cfg.get("min_faces", 500)),
        min_support=float(comp_cfg.get("min_support", 0.5)),
    )
    if not selected:
        raise StageError(
            "no connected component passed the support/face thresholds",
            detail="; ".join(f"#{row['index']}: {row['faces']} faces, support {row['support']}" for row in component_table[:4]),
        )

    local_keep = np.zeros(len(kept_submesh.faces), dtype=bool)
    for component in selected:
        local_keep[component.face_ids] = True
    original_faces = np.nonzero(keep)[0]
    final_keep = np.zeros(len(faces), dtype=bool)
    final_keep[original_faces[local_keep]] = True
    isolated = subset_faces(mesh, final_keep)
    observed_quality = mesh_quality(isolated)

    # 4b. inferred hole filling (config-gated and labelled) ----------------------
    hole_cfg = dict(section.get("hole_fill") or {})
    hole_fill: dict[str, Any] = {
        "enabled": bool(hole_cfg.get("enabled", False)),
        "applied": False,
        "inferred": True,
        "method": "boundary_loop_fan",
    }
    final_mesh = isolated
    if hole_fill["enabled"]:
        filled = fill_boundary_loops(
            isolated,
            max_hole_edges=int(hole_cfg.get("max_hole_edges", 5000)),
            max_holes=int(hole_cfg.get("max_holes", 64)),
        )
        final_mesh = filled.mesh
        hole_fill.update(filled.info)
        hole_fill["enabled"] = True
        hole_fill["inferred"] = True
    elif observed_quality["boundary_edges"] == 0:
        hole_fill["reason"] = "mesh is already closed"
    else:
        hole_fill["reason"] = "disabled by config"
    final_quality = mesh_quality(final_mesh)

    # 5. write artefacts (texture/UV preserved) ----------------------------------
    written = write_obj_triplet(
        final_mesh,
        loaded.texture,
        out_root,
        stem="isolated_textured",
        texture_name="isolated_texture_0.png",
    )
    ply_path = write_ply(final_mesh, out_root / "isolated_mesh.ply")

    # 6. up axis (F10) ------------------------------------------------------------
    plane_normal = plane.normal if plane is not None and plane_decision.get("removed") else None
    plane_support = float(plane.support) if plane is not None else 0.0
    up = estimate_up(
        frames=frames,
        plane_normal=plane_normal,
        plane_support=plane_support,
        agreement_min=float(up_cfg.get("agreement_min", 0.8)),
        max_angle_deg=float(up_cfg.get("max_angle_deg", 20.0)),
    )
    if not bool(up_cfg.get("enabled", True)):
        up = {
            "world_up": [0.0, 1.0, 0.0],
            "up_confidence": 0.0,
            "up_axis_estimated": False,
            "method": "disabled",
            "sources": "none",
        }
    meter.stop()

    # 7. metrics + report ---------------------------------------------------------
    surviving = np.nonzero(final_keep)[0]
    outside = support["outside"]
    mask_views = max(1, int(support["mask_views"]))
    contamination = float((outside[surviving] >= 0.5 * mask_views).mean()) if len(surviving) else 0.0
    votes_ratio = support["inside"][surviving] / mask_views if len(surviving) else np.array([])

    faces_in = int(len(faces))
    observed_faces = int(len(surviving))
    faces_out = int(len(final_mesh.faces))
    filled_faces = faces_out - observed_faces
    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "backend": backend_name,
        "method": "mask_vote + zbuffer_visibility + plane + component_support",
        "source": {
            "mesh": str(mesh_path),
            "sha256": _sha256_file(mesh_path),
            "kind": mesh_kind,
            "faces": faces_in,
            "vertices": int(len(vertices)),
            "has_uv": bool(loaded.has_uv),
            "texture": None if loaded.texture is None else {
                "size": list(loaded.texture.size),
                "reprojected": False,
            },
        },
        "params": {
            "mask_vote_min_views": min_votes,
            "visibility": vis_cfg,
            "plane": plane_cfg,
            "components": comp_cfg,
            "up": up_cfg,
            "hole_fill": hole_cfg,
        },
        "mask_support": {
            "mask_views": int(support["mask_views"]),
            "votes_percentiles": _percentiles(support["inside"]),
            "surviving_votes_ratio_percentiles": _percentiles(votes_ratio * 100.0),
            "per_view": support["per_view"],
        },
        "visibility": {
            "method": "disabled" if visibility is None else visibility.method,
            "resolution": None if visibility is None else visibility.resolution,
            "depth_tolerance_rel": None if visibility is None else visibility.depth_tolerance_rel,
            "views": None if visibility is None else visibility.views,
            "skipped": [] if visibility is None else visibility.skipped,
            "votes_percentiles": {} if visibility is None else _percentiles(visibility.votes[surviving]),
        },
        "plane": plane_decision,
        "components": {
            "in": int(len(components)),
            "out": int(len(selected)),
            "table": component_table,
        },
        "faces": {
            "in": faces_in,
            "observed_out": observed_faces,
            "out": faces_out,
            "filled_inferred": filled_faces,
            "removed_by_mask_vote": int((~mask_ok).sum()),
            "removed_by_visibility": int((mask_ok & ~visible_ok).sum()),
            "removed_by_plane": int((mask_ok & visible_ok & plane_faces).sum()),
            "removed_by_components": int(keep.sum() - observed_faces),
            "kept_fraction": round(observed_faces / max(1, faces_in), 5),
            "filled_fraction_of_output": round(filled_faces / max(1, faces_out), 5),
        },
        "mesh_quality": {"observed": observed_quality, "final": final_quality},
        "hole_fill": hole_fill,
        "unseen": {
            "visibility_removed_faces": int((mask_ok & ~visible_ok).sum()),
            "visibility_removed_bbox": None
            if not (mask_ok & ~visible_ok).any()
            else {
                "min": [
                    round(float(v), 4)
                    for v in centroids[mask_ok & ~visible_ok].min(axis=0)
                ],
                "max": [
                    round(float(v), 4)
                    for v in centroids[mask_ok & ~visible_ok].max(axis=0)
                ],
            },
            "filled_inferred_faces": filled_faces,
            "filled_inferred_bbox": hole_fill.get("filled_bbox"),
            "note": (
                "visibility_removed = faces that were never the nearest surface in any view "
                "(occluded, internal to the Poisson shell, or never photographed); "
                "filled_inferred = surfaces no camera observed, closed by a centroid fan and "
                "not measured"
            ),
            "label": "proxy/qualitative, not ground truth",
        },
        "proxies": {
            "background_contamination_proxy": round(contamination, 5),
            "definition": (
                "fraction of observed (not hole-filled) faces projecting outside the mask in "
                ">=50% of mask views"
            ),
            "label": "proxy, not ground truth",
        },
        "bbox_before": bounds(mesh),
        "bbox_after": bounds(final_mesh),
        "up": up,
        "artefacts": {name: str(path) for name, path in written.items()} | {"ply": str(ply_path)},
        "filtered": observed_faces < faces_in,
        "warnings": [] if loaded.has_uv else ["source mesh had no UVs; export will be untextured"],
    }
    if hole_fill.get("applied"):
        report["warnings"].append(
            f"{hole_fill.get('loops_filled')} boundary loop(s) were filled with inferred surfaces "
            f"({filled_faces} faces, {hole_fill.get('filled_fraction_of_output', 0)} of the output); "
            "a filled hole is inferred, not measured"
        )
    if hole_fill.get("skipped"):
        report["warnings"].append(
            f"{len(hole_fill['skipped'])} boundary loop(s) were left open (size caps); "
            "see hole_fill.skipped"
        )
    if visibility is not None and visibility.skipped:
        report["warnings"].append(
            f"{len(visibility.skipped)} view(s) produced no usable z-buffer; their visibility was not "
            "counted as evidence"
        )
    atomic_write_json(report_path, report)

    index.touch(STAGE)
    index.save(ctx.out("datasets", "index.json"))
    stats = build_stats(
        stage=STAGE,
        status="ok",
        meter=meter,
        counters={
            "faces_in": faces_in,
            "faces_out": faces_out,
            "observed_faces_out": observed_faces,
            "filled_faces": filled_faces,
            "components_in": int(len(components)),
            "components_out": int(len(selected)),
            "mask_views": int(support["mask_views"]),
            "mask_vote_min_views": min_votes,
            "visibility_views": 0 if visibility is None else visibility.views,
            "plane_removed": bool(plane_decision.get("removed")),
            "background_contamination_proxy": round(contamination, 5),
            "up_confidence": up.get("up_confidence"),
            "up_sources": up.get("sources"),
            "watertight_before": observed_quality["watertight"],
            "watertight_after": final_quality["watertight"],
            "boundary_edges_before": observed_quality["boundary_edges"],
            "boundary_edges_after": final_quality["boundary_edges"],
            "hole_fill_applied": bool(hole_fill.get("applied")),
            "holes_filled": int(hole_fill.get("loops_filled", 0) or 0),
            "filtered": observed_faces < faces_in,
        },
        views_used=[frame.image_name for frame in mask_frames],
        views_excluded=sorted(excluded),
        run_id=ctx.run_id,
        config_hash=ctx.config_hash,
    )
    write_stats(stage_dir / "stats.json", stats)
    ctx.write_run_manifest(
        {"isolate": {"views_used": [frame.image_name for frame in mask_frames],
                     "views_excluded": sorted(excluded)}},
        index=index,
    )
    ctx.logger.info(
        STAGE,
        "done",
        f"{faces_in} -> {faces_out} faces ({filled_faces} inferred), "
        f"{len(components)} -> {len(selected)} components, "
        f"watertight={final_quality['watertight']}, boundary_edges={final_quality['boundary_edges']}, "
        f"plane_removed={plane_decision.get('removed')}, up={up.get('up_confidence')}",
    )
    return StageResult(
        stage=STAGE,
        status="ok",
        outputs=[report_path, stage_dir / "stats.json", ply_path, written["obj"]],
        stats=stats,
        message=(
            f"{faces_out}/{faces_in} faces kept, {len(selected)}/{len(components)} components"
        ),
    )
