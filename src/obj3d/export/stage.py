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
from ..io.atomic import atomic_write_json, ensure_dir, replace_dir
from ..io.index import Index
from ..profiling.meter import Meter
from ..profiling.stats import build_stats, write_stats
from .gltf import GLB_NAME, OBJ_NAME, PLY_NAME, TEXTURE_NAME, verify_glb, write_glb, write_obj, write_ply
from .mesh import MeshData, centre_at_origin, load_mesh, rotate_up_to_y
from .metadata import build_evaluation, build_metadata, file_size, mesh_bounds
from .up import estimate_up

STAGE = "export"


def _resolve_mesh_path(cfg: Config, ctx: RunContext) -> Path:
    explicit = cfg.get("export.source_mesh") or cfg.get("export.mesh")
    isolate_enabled = bool(cfg.get("isolate.enabled", True))
    if explicit:
        path = Path(str(explicit))
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        return path
    if isolate_enabled:
        raise StageError(
            "export needs an explicit --mesh in this build: the isolate-aware resolution "
            "(reconstructions/<backend>/isolated_mesh.ply) lands in iteration 1d. "
            "Refusing to guess which mesh to export (review F1)."
        )
    raise UsageError("export requires --mesh <path> or export.source_mesh in the config")


def _count_components(mesh: trimesh.Trimesh) -> int:
    try:
        return int(len(mesh.split(only_watertight=False)))
    except Exception:  # pragma: no cover - defensive
        return 0


def _texture_coverage(mesh: trimesh.Trimesh, texture) -> float | None:
    uv = getattr(mesh.visual, "uv", None)
    if texture is None or uv is None or len(uv) == 0:
        return None
    uv = np.asarray(uv, dtype=np.float64)
    inside = ((uv >= 0.0) & (uv <= 1.0)).all(axis=1)
    return round(float(inside.mean()), 4)


def _load_index(ctx: RunContext) -> Index | None:
    index_path = ctx.out("datasets", "index.json")
    return Index.load(index_path) if index_path.is_file() else None


def _resolve_views(ctx: RunContext, index: Index | None) -> tuple[list[str], list[str]]:
    """Resolve the held-out set once (F2).

    Returns ``(views_used, views_excluded)``. A name that is not in ``index.json`` is a config
    error (exit 2), never a silent no-op; exclusion is applied to the in-memory index only,
    because ``index.json`` is not rewritten by a downstream stage (ARCHITECTURE.md ?5.1 item 3).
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


def run(cfg: Config, ctx: RunContext) -> StageResult:
    section = dict(ctx.section(STAGE))
    meter = Meter().start()
    try:
        # Validate --views-file / run.exclude_views before any work so a typo exits 2 (F2).
        index = _load_index(ctx)
        views_used, views_excluded = _resolve_views(ctx, index)

        mesh_path = _resolve_mesh_path(cfg, ctx)
        ctx.logger.info(STAGE, "load", "loading mesh", mesh=str(mesh_path))
        data: MeshData = load_mesh(mesh_path)

        preview = data.mesh.copy()
        up_cfg = dict(section.get("up_estimate") or {})
        up_info: dict[str, Any] = {
            "world_up": [0.0, 1.0, 0.0],
            "up_confidence": 0.0,
            "up_axis_estimated": False,
            "applied": False,
        }
        if bool(up_cfg.get("enabled", True)):
            estimate = estimate_up(
                preview,
                normal_tolerance_deg=float(up_cfg.get("normal_tolerance_deg", 10.0)),
                min_inlier_ratio=float(up_cfg.get("min_inlier_ratio", 0.15)),
                seed=int(cfg.get("run.seed", 0)),
            )
            up_info.update(estimate)
            threshold = float(section.get("up_confidence_min", 0.6))
            confidence = float(estimate.get("up_confidence") or 0.0)
            if confidence >= threshold:
                rotation = rotate_up_to_y(preview, np.asarray(estimate["world_up"], dtype=np.float64))
                up_info["applied"] = True
                up_info["rotation"] = np.asarray(rotation).round(6).tolist()
                ctx.logger.info(
                    STAGE, "up", "rotated to +Y", confidence=confidence, threshold=threshold
                )
            else:
                ctx.logger.info(
                    STAGE,
                    "up",
                    "up estimate below threshold; keeping the world frame",
                    confidence=confidence,
                    threshold=threshold,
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

            if glb_report is not None and not glb_report["has_uv"] and data.texture is not None:
                raise StageError(
                    "GLB has a texture but no UVs; refusing to publish a mis-textured object"
                )

            geometry = {
                "source": str(mesh_path),
                "source_sha256": _sha256(mesh_path),
                "after_isolation": False,
                "vertices": int(len(preview.vertices)),
                "faces": int(len(preview.faces)),
                "components": _count_components(preview),
                "is_watertight": bool(preview.is_watertight),
                "vertices_in": data.vertices_in,
                "faces_in": data.faces_in,
            }
            texture_info = {
                "count": 1 if data.texture is not None else 0,
                "max_size": max(data.texture.size) if data.texture is not None else None,
                "coverage": _texture_coverage(preview, data.texture),
                "reprojected": False,
            }
            stats_counts = {
                "vertices": geometry["vertices"],
                "faces": geometry["faces"],
                "glb_bytes": file_size(written.get("glb")) if "glb" in written else None,
            }
            performance = {
                "stage_runtime_s": meter.runtime_s,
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

            method = {
                "backend": "external_mesh",
                "backend_version": None,
                "pipeline": "export_only",
                "contract_version": "1.1.0",
                "config_hash": ctx.config_hash,
                "code_commit": _git_commit(),
            }
            units = {
                "scale": "unscaled",
                "metres_per_unit": None,
                "output_up_axis": "Y" if up_info.get("applied") else None,
            }
            warnings = list(data.warnings)
            if not up_info.get("applied"):
                warnings.append(
                    "up axis not applied (confidence below threshold); the GLB keeps the world frame"
                )
            if texture_info["count"] == 0:
                warnings.append("mesh has no texture; output is geometry only")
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
                isolation=None,  # never claim isolation that did not run (F1)
                versions=ctx.versions(),
                warnings=warnings,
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
            outputs=[final_dir / name for name in (GLB_NAME, OBJ_NAME, "metadata.json", "evaluation.json", "stats.json")],
            stats=stats_payload,
            message=f"{geometry['faces']} faces, up_applied={up_info.get('applied')}",
            warnings=list(warnings),
        )
    finally:
        if meter._thread is not None and meter._thread.is_alive():  # pragma: no cover
            meter.stop()


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        import subprocess

        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=str(Path(__file__).resolve().parents[3]),
        )
        return out.stdout.strip() or None
    except Exception:  # pragma: no cover
        return None
