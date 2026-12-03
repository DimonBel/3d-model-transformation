"""Stage 6 — cameras (ARCHITECTURE.md §2 row 6, §3.3).

COLMAP sparse SfM on the ORIGINAL images. The object mask is **not** used by default (camera
geometry must not depend on segmentation), and held-out views are registered like any other image —
SfM is shared infrastructure (PROTOCOL §3.2, F2). Failures are reported, never papered over.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from ..config import Config
from ..context import RunContext
from ..contracts import StageResult
from ..errors import StageError
from ..io.atomic import atomic_write_json, read_json
from ..io.index import Index
from ..profiling.meter import Meter
from ..profiling.stats import build_stats, write_stats
from .colmap import ColmapResult, ColmapRunner, colmap_version, require_pycolmap
from .models import build_camera_models
from .report import build_report

STAGE = "cameras"


def _sha256_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _publish_sparse(source: Path, destination: Path) -> Path:
    """Copy the COLMAP model to the published location (``cameras/sparse/0``)."""
    source = Path(source)
    destination = Path(destination)
    if source.resolve() == destination.resolve():
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    return destination


def _processed_names(index: Index, excluded: set[str]) -> list[str]:
    """Views to attempt: **every** image in the index.

    SfM is shared infrastructure (PROTOCOL §3.2): a view without an object mask, or a view the
    object pipeline deactivated (blurry/duplicate/absent), can still contribute camera geometry,
    and held-out views must be registered for the benchmark's leak check (F2). Camera estimation
    therefore depends on *decodability* only — never on the object selection.
    """
    return [view.image_name for view in index.views]


def _attempt(
    runner: ColmapRunner,
    names: list[str],
    *,
    single_camera: bool,
    cfg: dict[str, Any],
) -> ColmapResult:
    runner.cfg = cfg
    return runner.run(names, single_camera=single_camera)


def decide_single_camera(
    *,
    mode: str,
    manifest_by_name: dict[str, dict[str, Any]],
    names: list[str],
    sizes: set[tuple[int, int]],
) -> tuple[bool, dict[str, Any]]:
    """Decide COLMAP's SINGLE vs PER_IMAGE camera mode, including the EXIF focal length.

    ``auto`` requires one image size **and** one ``(make, model, focal)`` signature **and** a
    focal value for every view. A zoom series (same body/model, different focal length) or a set
    with missing focal EXIF is therefore per-image instead of being forced to one wrong K (review
    F7). The decision and its reason are recorded in ``cameras/report.json``.
    """
    if mode in ("true", "single", "yes"):
        return True, {"mode": mode, "value": True, "reason": "explicitly enabled in config"}
    if mode in ("false", "per_image", "no"):
        return False, {"mode": mode, "value": False, "reason": "explicitly disabled in config"}

    from .colmap import exif_signature, focal_value

    signatures = exif_signature(manifest_by_name, names)
    focals = {name: focal_value(manifest_by_name.get(name)) for name in names}
    missing = sorted(name for name, value in focals.items() if value is None)
    distinct_focals = sorted({value for value in focals.values() if value is not None})
    if len(sizes) != 1:
        reason = f"{len(sizes)} distinct image sizes"
    elif len(signatures) != 1:
        reason = f"{len(signatures)} distinct EXIF (make, model, focal) signatures"
    elif missing:
        reason = f"EXIF focal length absent for {len(missing)} view(s); cannot confirm one lens"
    else:
        reason = "one image size and one EXIF (make, model, focal) signature"
    single = len(sizes) == 1 and len(signatures) == 1 and not missing
    return single, {
        "mode": mode,
        "value": single,
        "reason": reason,
        "image_size_count": len(sizes),
        "signature_count": len(signatures),
        "distinct_focals": distinct_focals,
        "focal_missing": missing,
    }


def run(cfg: Config, ctx: RunContext, *, force: bool = False) -> StageResult:
    section = dict(ctx.section(STAGE))
    index = ctx.load_index()
    excluded = set(ctx.resolve_exclusions(index))
    data_root = ctx.data_root()
    manifest_path = ctx.out("datasets", "manifest.json")
    manifest = read_json(manifest_path) if manifest_path.is_file() else {"images": []}
    manifest_by_name = {row["image_name"]: row for row in manifest.get("images", [])}

    names = _processed_names(index, excluded)
    if not names:
        raise StageError("no views to register (index is empty)")
    single_mode = str(section.get("single_camera", "auto")).lower()
    sizes = {(index.by_name(n).width, index.by_name(n).height) for n in names if index.by_name(n)}
    single_camera, single_info = decide_single_camera(
        mode=single_mode, manifest_by_name=manifest_by_name, names=names, sizes=sizes
    )

    workspace = ctx.ensure("cameras", "work")
    meter = Meter().start()
    runner = ColmapRunner(
        image_dir=data_root,
        workspace=workspace,
        cfg=section,
        threads=int(cfg.get("run.threads", 6)),
        device=str(cfg.get("run.device", "auto")),
    )

    attempts: list[dict[str, Any]] = []
    fallback_used = False
    published = ctx.out("cameras", "sparse", "0")
    work_sparse = workspace / "sparse" / "0"
    existing = published if (published / "images.bin").is_file() else (
        work_sparse if (work_sparse / "images.bin").is_file() else None
    )
    if not force and existing is not None:
        # resumable at COLMAP's own granularity: an existing model is loaded, not recomputed
        pycolmap = require_pycolmap()
        reconstruction = pycolmap.Reconstruction(str(existing))
        result = ColmapResult(
            reconstruction=reconstruction,
            timings={"reused_s": 0.0},
            applied={"reused_existing_model": True},
            database_path=workspace / "database.db",
            sparse_dir=existing.parent,
            device=str(cfg.get("run.device", "auto")),
            warnings=[],
        )
        ctx.logger.info(STAGE, "reuse", "loaded existing sparse model", path=str(existing))
    else:
        result = _attempt(runner, names, single_camera=single_camera, cfg=section)
    registered = result.reconstruction.num_reg_images()
    attempts.append({"params": _brief(section), "registered": registered, **result.timings})

    min_fraction = float(section.get("min_registered_fraction", 0.6))
    if registered / max(1, len(names)) < min_fraction:
        # exactly one retry, recorded: sequential -> exhaustive, or looser mapping constraints
        fallback = dict(section)
        if str(section.get("matcher", "exhaustive")) == "sequential":
            fallback["matcher"] = "exhaustive"
            note = "retry with exhaustive matching"
        else:
            mapper = dict(section.get("mapper") or {})
            mapper["min_num_matches"] = 10
            fallback["mapper"] = mapper
            note = "retry with min_num_matches=10"
        ctx.logger.warning(
            STAGE,
            "fallback",
            f"{registered}/{len(names)} registered (< {min_fraction:.0%}); {note}",
        )
        retry = _attempt(runner, names, single_camera=single_camera, cfg=fallback)
        attempts.append({"params": _brief(fallback), "registered": retry.reconstruction.num_reg_images(), **retry.timings, "note": note})
        fallback_used = True
        if retry.reconstruction.num_reg_images() >= registered:
            result, section = retry, fallback
            registered = retry.reconstruction.num_reg_images()
    meter.stop()

    camera_models_path = ctx.out("cameras", "camera_models.json")
    source_sparse = result.sparse_dir / "0" if result.sparse_dir else None
    published_sparse = None
    if source_sparse is not None and source_sparse.is_dir():
        published_sparse = _publish_sparse(source_sparse, ctx.out("cameras", "sparse", "0"))
    sparse_files = list((published_sparse or result.sparse_dir or workspace).rglob("*.bin"))
    payload, unregistered = build_camera_models(
        reconstruction=result.reconstruction,
        index=index,
        processed_names=names,
        colmap_version=colmap_version(),
        colmap_sha256=_sha256_files(sparse_files) if sparse_files else None,
        sparse_rel="cameras/sparse/0",
        run_id=ctx.run_id,
    )
    atomic_write_json(camera_models_path, payload)

    report = build_report(
        reconstruction=result.reconstruction,
        camera_payload=payload,
        unregistered=unregistered,
        processed_names=names,
        timings=result.timings,
        applied=result.applied,
        params={**_brief(section), "single_camera": single_camera, "matcher": section.get("matcher")},
        warnings=result.warnings,
        run_id=ctx.run_id,
        data_root=str(data_root),
    )
    report["attempts"] = attempts
    report["fallback_used"] = fallback_used
    report["single_camera"] = single_info
    report_path = atomic_write_json(ctx.out("cameras", "report.json"), report)

    # unregistered views: honest failure, deactivated downstream (never a fabricated pose)
    deactivated = 0
    failed_names = {row["image_name"] for row in unregistered}
    for name in failed_names:
        view = index.by_name(name)
        if view is not None and view.active and name not in excluded:
            view.active = False
            view.drop_reason = "unregistered"
            deactivated += 1
    index.touch(STAGE)
    index_path = index.save(ctx.out("datasets", "index.json"))

    fraction = report["counts"]["registered_fraction"]
    stats = build_stats(
        stage=STAGE,
        status="ok",
        meter=meter,
        counters={
            "n_input": len(names),
            "n_registered": len(payload["views"]),
            "n_unregistered": len(unregistered),
            "registered_fraction": fraction,
            "mean_reproj_err_px": report["reprojection"]["mean_reproj_err_px"],
            "median_reproj_err_px": report["reprojection"]["median_of_image_means_px"],
            "n_points3d": report["counts"]["points3d"],
            "components": report["structure"]["components"]["count"],
            "fallback_used": fallback_used,
            "reused": bool(result.applied.get("reused_existing_model", False)),
            "reused_s": result.timings.get("reused_s"),
            "single_camera": single_camera,
            "single_camera_reason": single_info["reason"],
            "deactivated": deactivated,
            "features_s": result.timings.get("features_s"),
            "matching_s": result.timings.get("matching_s"),
            "mapping_s": result.timings.get("mapping_s"),
            "colmap_version": payload["source"]["version"],
            "device": result.device,
        },
        views_used=names,
        views_excluded=sorted(excluded),
        run_id=ctx.run_id,
        config_hash=ctx.config_hash,
    )
    write_stats(ctx.out("cameras", "stats.json"), stats)
    ctx.write_run_manifest(
        {"cameras": {"views_used": names, "views_excluded": sorted(excluded)}}, index=index
    )

    ctx.logger.info(
        STAGE,
        "done",
        f"{len(payload['views'])}/{len(names)} registered ({fraction:.1%}), "
        f"reproj {report['reprojection']['mean_reproj_err_px']} px",
    )
    if fraction < float(section.get("min_registered_fraction", 0.6)):
        raise StageError(
            f"registration below threshold: {fraction:.1%} < "
            f"{section.get('min_registered_fraction')} after {'one retry' if fallback_used else 'no retry'}; "
            "see cameras/report.json for the failed views",
            detail=f"{len(unregistered)} unregistered: "
            + ", ".join(sorted(failed_names)[:5]),
        )
    if fraction < 0.8:
        ctx.logger.warning(STAGE, "low_registration", f"only {fraction:.1%} of views registered")

    return StageResult(
        stage=STAGE,
        status="ok",
        outputs=[camera_models_path, report_path, ctx.out("cameras", "stats.json"), index_path],
        stats=stats,
        message=(
            f"{len(payload['views'])}/{len(names)} registered, reproj "
            f"{report['reprojection']['mean_reproj_err_px']} px"
        ),
    )


def _brief(section: dict[str, Any]) -> dict[str, Any]:
    return {
        "camera_model": section.get("camera_model"),
        "matcher": section.get("matcher"),
        "max_image_size": (section.get("feature") or {}).get("max_image_size"),
        "use_gpu": (section.get("feature") or {}).get("use_gpu"),
        "min_num_matches": (section.get("mapper") or {}).get("min_num_matches"),
    }


def load_camera_models(path: Path) -> dict[str, Any]:
    """Read ``camera_models.json`` and validate the invariants a backend relies on."""
    import numpy as np

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("extrinsic_convention") != "world_to_cam":
        raise StageError("camera_models.json must use world_to_cam extrinsics")
    for row in payload.get("views", []):
        K = np.asarray(row["K"], dtype=np.float64)
        R = np.asarray(row["R_wc"], dtype=np.float64)
        t = np.asarray(row["t_wc"], dtype=np.float64)
        if K.shape != (3, 3):
            raise StageError(f"{row['image_name']}: K is not 3x3")
        if R.shape != (3, 3) or t.shape != (3,):
            raise StageError(f"{row['image_name']}: R/t shape is wrong")
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or abs(np.linalg.det(R) - 1.0) > 1e-6:
            raise StageError(f"{row['image_name']}: R_wc is not a rotation matrix")
        if K[0, 0] <= 0 or K[1, 1] <= 0:
            raise StageError(f"{row['image_name']}: non-positive focal length")
    return payload
