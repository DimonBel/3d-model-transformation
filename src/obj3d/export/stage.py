"""Stage 7 — export (ARCHITECTURE.md §2 row 10, review F1).

Input is an explicit mesh path in this build. The isolate-aware resolution
(``reconstructions/<backend>/isolated_mesh.ply`` when ``isolate.enabled``) is wired in iteration
1d; until then a run without ``--mesh`` fails loudly instead of silently picking a pre-isolation
mesh (that was the P0 the reviewer found).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from ..config import Config
from ..context import RunContext
from ..contracts import StageResult
from ..errors import ConfigError, StageError, UsageError
from ..io.atomic import atomic_write_json, ensure_dir, read_json, replace_dir
from ..io.index import Index
from ..isolate.holes import mesh_quality, weld
from ..profiling.meter import Meter
from ..profiling.stats import build_stats, write_stats
from .gltf import (
    CLOSED_PLY_NAME,
    GLB_NAME,
    OBJ_NAME,
    PLY_NAME,
    TEXTURE_NAME,
    verify_glb,
    write_glb,
    write_obj,
    write_ply,
)
from .mesh import MeshData, centre_at_origin, load_mesh, rotate_up_to_y
from .metadata import build_evaluation, build_metadata, file_size, mesh_bounds
from .up import estimate_up

STAGE = "export"


def _resolve_mesh_source(cfg: Config, ctx: RunContext) -> tuple[Path, str, bool, dict | None]:
    """Resolve the mesh to export and whether the resolved artefact is post-isolation.

    Returns ``(path, source_kind, from_isolation_stage, isolation_report)``. Resolution order for
    ``--from-reconstruction``: isolated_textured.obj -> isolated_mesh.ply -> textured.obj ->
    mesh.ply. ``from_isolation_stage`` follows the artefact, not ``report.filtered``: an isolate
    run that kept every face still produced an isolated artefact. ``filtered`` is recorded
    separately in the metadata (review F4).
    """
    explicit = cfg.get("export.source_mesh") or cfg.get("export.mesh")
    if explicit:
        path = Path(str(explicit))
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        return path, "external_mesh", False, None

    wants_reconstruction = str(cfg.get("export.source") or "").lower() == "reconstruction"
    if wants_reconstruction:
        backend = str(cfg.get("export.backend") or cfg.get("reconstruction.backend") or "photogrammetry")
        root = ctx.out("reconstructions", backend)
        report_path = ctx.out("isolate", "report.json")
        report = read_json(report_path) if report_path.is_file() else None
        isolated_obj = root / "isolated_textured.obj"
        isolated_ply = root / "isolated_mesh.ply"
        textured = root / "textured.obj"
        raw = root / "mesh.ply"
        if isolated_obj.is_file() and (root / "isolated_textured.mtl").is_file():
            return isolated_obj, f"{backend}:isolated_textured_obj", True, report
        if isolated_ply.is_file():
            return isolated_ply, f"{backend}:isolated_mesh", True, report
        if textured.is_file() and (root / "textured.mtl").is_file():
            return textured, f"{backend}:textured_obj", False, report
        if raw.is_file():
            return raw, f"{backend}:mesh", False, report
        raise StageError(
            f"no reconstruction mesh to export in {root} (looked for isolated_textured.obj, "
            "isolated_mesh.ply, textured.obj, mesh.ply); run `obj3d reconstruct` first"
        )

    if bool(cfg.get("isolate.enabled", True)):
        raise StageError(
            "export needs --mesh or --from-reconstruction in this build: the isolate-aware "
            "resolution (reconstructions/<backend>/isolated_textured.obj) lands with the isolate stage. "
            "Refusing to guess which mesh to export (review F1)."
        )
    raise UsageError("export requires --mesh <path>, --from-reconstruction or export.source_mesh")


def _source_reference(path: Path, output_root: Path) -> str:
    """Delivered provenance: output-relative when possible, basename otherwise (never a checkout)."""
    try:
        return Path(path).resolve().relative_to(Path(output_root).resolve()).as_posix()
    except ValueError:
        return Path(path).name


def _verify_isolate_report(
    report: dict | None,
    *,
    source_path: Path,
    loaded_faces: int,
    output_root: Path,
) -> tuple[str, list[str]]:
    """Check that ``isolate/report.json`` describes this artefact and this isolation input.

    Returns ``(status, reasons)`` with status one of ``ok``/``unverified``/``stale``. A stale pair
    (reconstructed mesh changed after the isolate run) must never be exported as current (F5).
    """
    if report is None:
        return "missing", ["isolate/report.json is missing"]
    reasons: list[str] = []
    faces = report.get("faces") or {}
    reported_faces = faces.get("out", faces.get("in"))
    if reported_faces is not None and int(reported_faces) != int(loaded_faces):
        reasons.append(
            f"loaded mesh has {loaded_faces} faces but isolate report says {reported_faces}"
        )
    source = report.get("source") or {}
    source_mesh = source.get("mesh")
    source_sha = source.get("sha256") or report.get("source_sha256")
    if source_mesh:
        source_file = Path(str(source_mesh))
        if not source_file.is_absolute():
            source_file = Path(output_root) / source_file
        if not source_file.is_file():
            reasons.append(f"isolate report source mesh is missing: {source_mesh}")
        elif source_sha:
            if _sha256(source_file) != str(source_sha):
                reasons.append("isolate report source SHA does not match the current source mesh")
        elif faces.get("in") is not None:
            try:
                source_faces = int(len(load_mesh(source_file).mesh.faces))
            except Exception:
                source_faces = None
            if source_faces is not None and source_faces != int(faces["in"]):
                reasons.append(
                    f"isolate report source has {faces['in']} faces but the current source "
                    f"mesh has {source_faces}"
                )
    if reasons:
        return "stale", reasons
    if not source_mesh or reported_faces is None:
        return "unverified", ["isolate report lacks source.mesh/faces.out; provenance not checkable"]
    return "ok", []


def _count_components(mesh: trimesh.Trimesh, isolate_report: dict | None = None) -> int:
    """Connected surface components; never 0 for a non-empty mesh.

    The isolation report is authoritative when isolation ran (it selected components explicitly).
    Otherwise the count is computed on position-welded topology, not ``mesh.split``: a non-indexed
    textured mesh has no shared vertex indices at all, and splitting it by its UV-seamed vertices
    reports thousands of phantom components (and copies a submesh per phantom).
    """
    if len(mesh.faces) == 0:
        return 0
    reported = ((isolate_report or {}).get("components") or {}).get("out")
    if reported is not None:
        try:
            return max(1, int(reported))
        except (TypeError, ValueError):  # pragma: no cover - defensive
            pass
    try:
        positions = np.asarray(mesh.vertices, dtype=np.float64)
        unique, inverse = np.unique(positions, axis=0, return_inverse=True)
        faces = inverse[np.asarray(mesh.faces, dtype=np.int64)]
        keep = (
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 0] != faces[:, 2])
        )
        faces = faces[keep]
        if len(faces) == 0:  # every triangle collapsed; the input was still non-empty
            return 1
        topology = trimesh.Trimesh(vertices=unique, faces=faces, process=False)
        adjacency = topology.face_adjacency
        if len(adjacency) == 0:  # isolated triangles: each is its own component
            return max(1, int(len(faces)))
        return max(1, int(len(trimesh.graph.connected_components(adjacency, min_len=1))))
    except Exception:  # pragma: no cover - defensive: never report a fake zero
        return 1


def _texture_coverage(mesh: trimesh.Trimesh, texture) -> dict | None:
    """Texture-atlas proxies: vertex-UV bounds, non-degenerate UV faces, atlas area.

    The old scalar (fraction of vertices with UVs in [0,1]) ignores degenerate UV triangles and
    atlas overlap, so it can report 1.0 on a broken atlas. It is kept as ``uv_inside_fraction``
    and explicitly labelled a proxy; the non-degenerate face fraction and the summed UV triangle
    area are reported alongside it (review F9).
    """
    uv = getattr(mesh.visual, "uv", None)
    if texture is None or uv is None or len(uv) == 0:
        return None
    uv = np.asarray(uv, dtype=np.float64)
    inside_vertex = ((uv >= 0.0) & (uv <= 1.0)).all(axis=1)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:  # pragma: no cover - load_mesh rejects empty meshes
        return {"uv_inside_fraction": round(float(inside_vertex.mean()), 4),
                "nondegenerate_uv_face_fraction": None, "atlas_utilisation": None,
                "method": "proxy"}
    uv_faces = uv[faces]
    edge_a = uv_faces[:, 1] - uv_faces[:, 0]
    edge_b = uv_faces[:, 2] - uv_faces[:, 0]
    areas = 0.5 * np.abs(edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])
    nondegenerate = areas > 1e-12
    face_inside = inside_vertex[faces].all(axis=1)
    usable = nondegenerate & face_inside
    low = uv.min(axis=0)
    high = uv.max(axis=0)
    bbox = np.clip(high - low, 0.0, 1.0)
    return {
        "uv_inside_fraction": round(float(inside_vertex.mean()), 4),
        "nondegenerate_uv_face_fraction": round(float(usable.mean()), 4),
        "atlas_utilisation": round(float(min(1.0, areas[nondegenerate].sum())), 4),
        "uv_bbox_fraction": round(float(bbox[0] * bbox[1]), 4),
        "degenerate_uv_faces": int((~nondegenerate).sum()),
        "method": (
            "proxy: vertex-UV bounds, UV triangle areas and bbox; overlapping atlas patches are "
            "counted once by area but not resolved, so this is not rasterised render coverage"
        ),
    }


def _load_index(ctx: RunContext) -> Index | None:
    index_path = ctx.out("datasets", "index.json")
    return Index.load(index_path) if index_path.is_file() else None


def _resolve_views(ctx: RunContext, index: Index | None) -> tuple[list[str], list[str]]:
    """Resolve the held-out set once (F2).

    Returns ``(views_used, views_excluded)``. A name that is not in ``index.json`` is a config
    error (exit 2), never a silent no-op; exclusion is applied to the in-memory index only,
    because ``index.json`` is not rewritten by a downstream stage (ARCHITECTURE.md §5.1 item 3).
    """
    if index is None:
        if ctx.exclude_views:
            raise ConfigError(
                "held-out views were requested but output/datasets/index.json does not exist; "
                "run ingest first"
            )
        return [], []
    excluded = ctx.resolve_exclusions(index)
    index.mark_excluded(excluded)
    return ctx.effective_names(index), excluded


def _source_images(index: Index | None, names: list[str]) -> list[dict[str, Any]]:
    """Only the effective views: a held-out image never appears in the provenance list (F2)."""
    if index is None:
        return []
    rows: list[dict[str, Any]] = []
    for name in names:
        view = index.by_name(name)
        if view is not None:
            rows.append({"name": view.image_name, "sha256": view.sha256, "used": True})
    return rows



def _geometry_only(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Position-welded, untextured copy of ``mesh`` for the topology verification artefact."""
    vertices, faces, _ = weld(mesh)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def run(cfg: Config, ctx: RunContext) -> StageResult:
    section = dict(ctx.section(STAGE))
    meter = Meter().start()
    try:
        # Validate --views-file / run.exclude_views before any work so a typo exits 2 (F2).
        index = _load_index(ctx)
        views_used, views_excluded = _resolve_views(ctx, index)

        mesh_path, source_kind, after_isolation, isolate_report = _resolve_mesh_source(cfg, ctx)
        ctx.logger.info(
            STAGE, "load", "loading mesh", mesh=str(mesh_path),
            source_kind=source_kind, after_isolation=after_isolation,
        )
        data: MeshData = load_mesh(mesh_path)

        # F5: the isolate report must describe this artefact and its source. A definite mismatch
        # aborts before anything is written; a report that cannot be checked is recorded as such.
        isolation_check: dict[str, Any] | None = None
        if after_isolation:
            status, reasons = _verify_isolate_report(
                isolate_report,
                source_path=mesh_path,
                loaded_faces=data.faces_in,
                output_root=ctx.output_root,
            )
            isolation_check = {"status": status, "reasons": reasons}
            if status == "stale":
                raise StageError(
                    "isolate report does not match the exported artefact: " + "; ".join(reasons)
                )
            if status == "missing":
                after_isolation = False

        preview = data.mesh.copy()
        up_cfg = dict(section.get("up_estimate") or {})
        up_info: dict[str, Any] = {
            "world_up": [0.0, 1.0, 0.0],
            "up_confidence": 0.0,
            "up_axis_estimated": False,
            "applied": False,
            "source": None,
        }
        # the isolate stage already fused plane + camera evidence (F10); prefer it over a mesh-only
        # estimate, which cannot see the ground plane
        isolate_up = dict((isolate_report or {}).get("up") or {})
        if isolate_up.get("world_up") and float(isolate_up.get("up_confidence") or 0.0) > 0.0:
            up_info.update(
                world_up=[float(v) for v in isolate_up["world_up"]],
                up_confidence=float(isolate_up.get("up_confidence") or 0.0),
                up_axis_estimated=bool(isolate_up.get("up_axis_estimated", True)),
                source="isolate",
                isolate_sources=isolate_up.get("sources"),
            )
        if up_info["source"] is None and bool(up_cfg.get("enabled", True)):
            estimate = estimate_up(
                preview,
                normal_tolerance_deg=float(up_cfg.get("normal_tolerance_deg", 10.0)),
                min_inlier_ratio=float(up_cfg.get("min_inlier_ratio", 0.15)),
                seed=int(cfg.get("run.seed", 0)),
            )
            up_info.update(estimate)
            up_info["source"] = "mesh_normals"
        if up_info.get("source") is not None:
            threshold = float(section.get("up_confidence_min", 0.6))
            confidence = float(up_info.get("up_confidence") or 0.0)
            if confidence >= threshold:
                rotation = rotate_up_to_y(preview, np.asarray(up_info["world_up"], dtype=np.float64))
                up_info["applied"] = True
                up_info["rotation"] = np.asarray(rotation).round(6).tolist()
                ctx.logger.info(
                    STAGE, "up", "rotated to +Y", confidence=confidence, threshold=threshold,
                    source=up_info["source"],
                )
            else:
                ctx.logger.info(
                    STAGE,
                    "up",
                    "up estimate below threshold; keeping the world frame",
                    confidence=confidence,
                    threshold=threshold,
                    source=up_info["source"],
                )

        offset = [0.0, 0.0, 0.0]
        if bool(section.get("center_at_origin", True)):
            applied = centre_at_origin(preview)
            offset = [round(float(v), 6) for v in applied]

        final_dir = ctx.out("final")
        staging = Path(tempfile.mkdtemp(prefix=".final-tmp-", dir=str(ctx.output_root)))
        try:
            written: dict[str, Path] = {}
            formats = [f.lower() for f in section.get("formats", ["glb", "obj", "ply"])]

            glb_report: dict[str, Any] | None = None
            if "glb" in formats:
                written["glb"] = write_glb(preview, staging / GLB_NAME)
                glb_report = verify_glb(written["glb"])
            if "obj" in formats:
                obj_files = write_obj(preview, data.texture, staging)
                written.update({f"obj_{k}": v for k, v in obj_files.items()})
            if "ply" in formats:
                written["ply"] = write_ply(preview, staging / PLY_NAME)
            # Geometry-only verification artefact: a textured GLB keeps one vertex per UV/normal
            # corner, so its is_watertight can be false although the surface is closed. This PLY
            # is position-welded and untextured, so a reviewer can test the geometry directly.
            closed_mesh = _geometry_only(preview)
            written["closed_ply"] = write_ply(closed_mesh, staging / CLOSED_PLY_NAME)

            if glb_report is not None and not glb_report["has_uv"] and data.texture is not None:
                raise StageError(
                    "GLB has a texture but no UVs; refusing to publish a mis-textured object"
                )

            geometry = {
                # delivered provenance is output-relative (or basename), never the user's checkout
                "source": _source_reference(mesh_path, ctx.output_root),
                "source_kind": source_kind,
                "source_sha256": _sha256(mesh_path),
                "after_isolation": bool(after_isolation),
                "isolation_filtered": bool((isolate_report or {}).get("filtered"))
                if isolate_report is not None
                else None,
                "isolation_report": isolation_check,
                "vertices": int(len(preview.vertices)),
                "faces": int(len(preview.faces)),
                "components": _count_components(
                    preview,
                    isolate_report
                    if after_isolation
                    and (isolation_check or {}).get("status") in (None, "ok", "unverified")
                    else None,
                ),
                "is_watertight": bool(preview.is_watertight),
                "vertices_in": data.vertices_in,
                "faces_in": data.faces_in,
                "welding": data.welded,
            }
            # Topology is measured on position-welded geometry, not on the textured vertex soup:
            # UV/normal seams duplicate vertices and make trimesh's is_watertight false even for a
            # closed surface (documented in docs/ARCHITECTURE.md; object_closed.ply is the check).
            quality = mesh_quality(data.mesh)
            hole_fill = dict((isolate_report or {}).get("hole_fill") or {})
            geometry.update(
                watertight=quality["watertight"],
                winding_consistent=quality["winding_consistent"],
                boundary_edges=quality["boundary_edges"],
                nonmanifold_edges=quality["nonmanifold_edges"],
                welded_vertices=quality["vertices"],
                euler=quality["euler"],
                hole_filled=bool(hole_fill.get("applied")),
                topology_method=(
                    "position-welded (UV/normal seams merged); object_closed.ply is the "
                    "geometry-only verification artefact"
                ),
                verification_ply=CLOSED_PLY_NAME,
            )
            geometry["is_watertight"] = quality["watertight"]
            coverage_detail = _texture_coverage(preview, data.texture)
            texture_info = {
                "count": 1 if data.texture is not None else 0,
                "max_size": max(data.texture.size) if data.texture is not None else None,
                "coverage": (coverage_detail or {}).get("uv_inside_fraction"),
                "coverage_is_proxy": True,
                "coverage_detail": coverage_detail,
                "reprojected": False,
            }
            stats_counts = {
                "vertices": geometry["vertices"],
                "faces": geometry["faces"],
                "glb_bytes": file_size(written.get("glb")) if "glb" in written else None,
            }
            export_runtime_s = round(float(meter.runtime_s), 3)
            runtime_backend = str(cfg.get("reconstruction.backend") or "photogrammetry")
            upstream_s, runtime_sources, runtime_flags = _pipeline_runtime(
                ctx.output_root, runtime_backend
            )
            reused_stages = sorted(name for name, flag in runtime_flags.items() if flag["reused"])
            skipped_stages = sorted(name for name, flag in runtime_flags.items() if flag["skipped"])
            pipeline_total = round((upstream_s or 0.0) + export_runtime_s, 3)
            if upstream_s is None:
                total_note = (
                    "no upstream stage stats.json found; pipeline_total_runtime_s equals "
                    "export_runtime_s"
                )
            elif reused_stages:
                total_note = (
                    "reused stages are excluded from pipeline_total_runtime_s because their "
                    "runtime was not measured: " + ", ".join(reused_stages)
                )
            else:
                total_note = None
            performance = {
                "export_runtime_s": export_runtime_s,
                "pipeline_total_runtime_s": pipeline_total,
                "pipeline_total_source": (
                    "sum of recorded output/<stage>/stats.json runtime_s for upstream stages "
                    "(reused/skipped stages excluded) + export_runtime_s"
                ),
                "pipeline_runtime_by_stage_s": runtime_sources,
                "pipeline_stage_flags": runtime_flags,
                "pipeline_reused_stages": reused_stages,
                "pipeline_skipped_stages": skipped_stages,
                "pipeline_total_is_export_only": upstream_s is None,
                "pipeline_total_note": total_note,
                "peak_rss_mb": round(meter.peak_rss_mb, 1) if meter.peak_rss_mb else None,
                "peak_vram_mb": round(meter.peak_vram_mb, 1) if meter.peak_vram_mb else None,
                "output_bytes": sum(file_size(p) or 0 for p in written.values()),
            }
            cameras = None
            report_path = ctx.out("cameras", "report.json")
            if report_path.is_file():
                from ..io.atomic import read_json

                report = read_json(report_path)
                cameras = {
                    "registered": report.get("n_registered"),
                    "input": report.get("n_input"),
                    "registered_fraction": report.get("registered_fraction"),
                    "mean_reproj_err_px": report.get("mean_reproj_err_px"),
                }

            code_commit, code_commit_error, code_commit_repository = _git_commit()
            method = {
                "backend": "external_mesh" if source_kind == "external_mesh" else "photogrammetry",
                "backend_version": None,
                "pipeline": "export_only"
                if source_kind == "external_mesh"
                else ("photogrammetry_isolated" if after_isolation else "photogrammetry_pre_isolation"),
                "contract_version": "1.2.0",
                "config_hash": ctx.config_hash,
                "code_commit": code_commit,
                "code_commit_source": "git rev-parse --short=12 HEAD in the pipeline checkout",
                "code_commit_repository": code_commit_repository,
                "code_commit_error": code_commit_error,
            }
            units = {
                "scale": "unscaled",
                "metres_per_unit": None,
                "output_up_axis": "Y" if up_info.get("applied") else None,
            }
            warnings = list(data.warnings)
            isolation_summary = None
            if after_isolation and isolate_report:
                isolation_summary = {
                    "method": isolate_report.get("method"),
                    "filtered": bool(isolate_report.get("filtered")),
                    "faces_in": isolate_report.get("faces", {}).get("in"),
                    "faces_out": isolate_report.get("faces", {}).get("out"),
                    "components_in": isolate_report.get("components", {}).get("in"),
                    "components_out": isolate_report.get("components", {}).get("out"),
                    "plane_removed": isolate_report.get("plane", {}).get("removed"),
                    "background_contamination_proxy": isolate_report.get("proxies", {}).get(
                        "background_contamination_proxy"
                    ),
                    "support_mean_p50": isolate_report.get("mask_support", {})
                    .get("votes_percentiles", {})
                    .get("p50"),
                    "hole_fill": isolate_report.get("hole_fill"),
                    "mesh_quality": isolate_report.get("mesh_quality"),
                    "report": "isolate/report.json",
                }
                if (isolation_check or {}).get("status") == "unverified":
                    warnings.append(
                        "isolated artefact provenance is unverified: "
                        + "; ".join((isolation_check or {}).get("reasons") or [])
                    )
            elif after_isolation:  # pragma: no cover - isolate artefacts without a report
                isolation_summary = {"report": None}
                warnings.append("isolated artefact found but isolate/report.json is missing")
            else:
                warnings.append(
                    "isolation has not run: this mesh is pre-isolation "
                    "(geometry.after_isolation: false) and may contain surroundings"
                )
            if not up_info.get("applied"):
                warnings.append(
                    "up axis not applied (confidence below threshold); the GLB keeps the world frame"
                )
            if texture_info["count"] == 0:
                warnings.append("mesh has no texture; output is geometry only")
            if hole_fill.get("applied"):
                warnings.append(
                    f"{hole_fill.get('loops_filled')} boundary loop(s) were filled with inferred "
                    f"surfaces ({int(hole_fill.get('faces_added') or 0)} faces); a filled hole is "
                    "inferred, not measured"
                )
            mesh_info = {
                "quality": quality,
                "hole_fill": hole_fill or {"enabled": False, "applied": False, "inferred": True},
                "verification_artefact": {
                    "path": CLOSED_PLY_NAME,
                    "format": "ply",
                    "texture": False,
                    "welded": "position",
                    "watertight": quality["watertight"],
                    "note": (
                        "geometry only; UV/normal seams are merged so topology can be tested "
                        "independently of the textured GLB"
                    ),
                },
            }
            metadata = build_metadata(
                dataset=cfg.get("run.dataset"),
                target=cfg.get("run.target"),
                method=method,
                units=units,
                up={k: up_info.get(k) for k in ("world_up", "up_confidence", "up_axis_estimated", "applied")},
                geometry=geometry,
                texture=texture_info,
                bounds=mesh_bounds(preview),
                cameras=cameras,
                source_images=_source_images(index, views_used),
                isolation=isolation_summary,
                versions=ctx.versions(),
                warnings=warnings,
                mesh=mesh_info,
            )
            metadata["export"] = {
                "formats": formats,
                "centre_offset": offset,
                "source_vertices": data.vertices_in,
                "glb": glb_report,
            }
            evaluation = build_evaluation(
                geometry=geometry,
                texture=texture_info,
                cameras=cameras,
                performance=performance,
                ground_truth=False,
                notes=[
                    "export-only build: an external mesh was provided, no reconstruction stage ran",
                ],
            )
            atomic_write_json(staging / "metadata.json", metadata)
            atomic_write_json(staging / "evaluation.json", evaluation)

            meter.stop()
            stats_payload = build_stats(
                stage=STAGE,
                status="ok",
                meter=meter,
                counters={**stats_counts, "formats": ",".join(formats)},
                views_used=views_used,
                views_excluded=views_excluded,
                run_id=ctx.run_id,
                config_hash=ctx.config_hash,
            )
            write_stats(staging / "stats.json", stats_payload)

            ensure_dir(final_dir.parent)
            replace_dir(staging, final_dir)
        except Exception:
            import shutil

            shutil.rmtree(staging, ignore_errors=True)
            raise

        ctx.logger.info(
            STAGE,
            "done",
            "exported object",
            faces=geometry["faces"],
            up_applied=up_info.get("applied"),
            glb=bool(glb_report),
        )
        ctx.write_run_manifest(
            {"export": {"views_used": views_used, "views_excluded": views_excluded}},
            index=index,
        )
        return StageResult(
            stage=STAGE,
            status="ok",
            outputs=[
                final_dir / name
                for name in (
                    GLB_NAME,
                    OBJ_NAME,
                    PLY_NAME,
                    CLOSED_PLY_NAME,
                    "metadata.json",
                    "evaluation.json",
                    "stats.json",
                )
            ],
            stats=stats_payload,
            message=f"{geometry['faces']} faces, up_applied={up_info.get('applied')}",
            warnings=list(warnings),
        )
    finally:
        if meter._thread is not None and meter._thread.is_alive():  # pragma: no cover
            meter.stop()


def _active_names(output_root: Path) -> list[str]:
    index_path = Path(output_root) / "datasets" / "index.json"
    if not index_path.is_file():
        return []
    return [v.image_name for v in Index.load(index_path).active()]


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


_STATS_LOCATIONS: dict[str, tuple[str, ...]] = {
    "ingest": ("datasets/stats.json",),
    "detect": ("detections/stats.json",),
    "identity": ("detections/stats_identity.json",),
    "segment": ("masks/stats.json",),
    "preprocess": ("datasets/stats_preprocess.json",),
    "cameras": ("cameras/stats.json",),
    "identity_recheck": ("detections/stats_identity_recheck.json",),
    "reconstruct": ("reconstructions/{backend}/stats.json",),
    "isolate": ("isolate/stats.json",),
}


def _pipeline_runtime(
    output_root: Path, backend: str = "photogrammetry"
) -> tuple[float | None, dict[str, float], dict[str, dict[str, bool]]]:
    """Sum recorded upstream runtimes; also return per-stage reused/skipped flags.

    Stage stats live in their own artefact directories (``datasets/stats.json``,
    ``masks/stats.json``, ``detections/stats_identity.json``, ``reconstructions/<backend>/stats.json``
    ...), not ``<stage>/stats.json``. A stage that reused an existing artefact did not measure the
    real work (the ~8 min SfM behind a reused ``cameras`` stage is the motivating case), so it is
    recorded but excluded from the returned total and named in the metadata note. The export pass
    itself is never presented as the pipeline total.
    """
    per_stage: dict[str, float] = {}
    flags: dict[str, dict[str, bool]] = {}
    measured_total = 0.0
    for stage, locations in _STATS_LOCATIONS.items():
        for template in locations:
            path = Path(output_root) / template.format(backend=backend)
            if not path.is_file():
                continue
            try:
                payload = read_json(path)
            except Exception:  # pragma: no cover - corrupt stats must not break export
                continue
            if payload.get("stage") not in (stage, None):
                continue
            counters = payload.get("counters") or {}
            skipped = bool(payload.get("skipped"))
            reused = bool(counters.get("reused"))
            flags[stage] = {"reused": reused, "skipped": skipped}
            runtime = 0.0 if skipped else float(payload.get("runtime_s") or 0.0)
            per_stage[stage] = round(runtime, 3)
            if not skipped and not reused:
                measured_total += runtime
            break
    return (round(measured_total, 3) if per_stage else None), per_stage, flags


def _git_commit(root: Path | None = None) -> tuple[str | None, str | None, str | None]:
    """Return ``(commit, error, repository)`` for the checkout that contains this package.

    Never points at an unrelated parent repository: the package directory must be a git
    top-level (not merely nested somewhere) and must carry the project's ``pyproject.toml``.
    The repository name is recorded too, so a private checkouts commit can never masquerade as
    the public pipeline. When git is unavailable the caller records ``null`` plus the reason.
    """
    import subprocess

    repo_root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    if not (repo_root / "pyproject.toml").is_file():
        return None, f"not a source checkout: {repo_root / 'pyproject.toml'} is missing", None
    try:
        top = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if top.returncode != 0:
            return None, (top.stderr or "git rev-parse --show-toplevel failed").strip(), None
        toplevel = Path(top.stdout.strip()).resolve()
        if toplevel != repo_root.resolve():
            return None, f"package is not at the git root: {toplevel}", None
        rev = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if rev.returncode != 0:
            return None, (rev.stderr or "git rev-parse HEAD failed").strip(), None
        commit = rev.stdout.strip()
        if not commit:
            return None, "git rev-parse HEAD returned nothing", toplevel.name
        return commit, None, toplevel.name
    except FileNotFoundError:
        return None, "git executable not found", None
    except Exception as exc:  # pragma: no cover - defensive
        return None, f"{type(exc).__name__}: {exc}", None
