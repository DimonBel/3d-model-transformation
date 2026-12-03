"""Runner: turn stage artefacts into a ``ReconstructionInput`` and dispatch to a backend.

This is the only place that decides *which* views a backend may see (ARCHITECTURE §3.1):
active in the viewset, not held out, registered by SfM, and carrying a usable mask — in
``index.json`` order, renumbered densely because the contract requires ``view_id == position``.
The original ``index.json`` ids are preserved in ``run.json`` so results can be traced back.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..cameras.models import colmap_params
from ..config import Config
from ..context import RunContext
from ..contracts import StageResult
from ..errors import EnvironmentProblem, StageError
from ..io.atomic import atomic_write_json, read_json
from ..io.index import Index
from ..profiling.meter import Meter
from ..profiling.stats import build_stats, write_stats
from ..reconstruction import get_backend, load_backends
from ..reconstruction.base import (
    CONTRACT_VERSION,
    BackendUnavailable,
    DatasetMetadata,
    ExtrinsicConvention,
    Intrinsics,
    MaskState,
    ReconstructionError,
    ReconstructionInput,
    ReconstructionResult,
    ScaleStatus,
    View,
)

STAGE = "reconstruct"
USABLE_MASK_STATES = {"clean", "partial", "occluded"}


@dataclass(slots=True)
class Selection:
    views: list[View]
    original_ids: list[int]
    excluded: list[str] = field(default_factory=list)
    dropped: dict[str, list[str]] = field(default_factory=dict)
    considered: int = 0

    @property
    def counts(self) -> dict[str, int]:
        return {reason: len(names) for reason, names in sorted(self.dropped.items())}

    def drop(self, reason: str, name: str) -> None:
        self.dropped.setdefault(reason, []).append(name)


def _read_json(path: Path, what: str) -> dict[str, Any]:
    if not path.is_file():
        raise StageError(f"{what} missing at {path}; run the previous stage first")
    try:
        return read_json(path)
    except json.JSONDecodeError as exc:  # pragma: no cover - corrupt artefact
        raise StageError(f"{what} is not valid JSON: {exc}") from exc


def _sparse_model_dir(output_root: Path) -> Path | None:
    candidate = Path(output_root) / "cameras" / "sparse" / "0"
    if (candidate / "images.bin").is_file() or (candidate / "images.txt").is_file():
        return candidate
    return None


def _stabilise_rotation(rotation: np.ndarray) -> np.ndarray:
    """Re-orthonormalise a rotation that came back through JSON (float drift only).

    An SVD projection cannot turn ``R`` into ``Rᵀ``: both are valid rotations. Detecting a
    transposed pose needs the camera centre, which is what the 1c contract test does.
    """
    u, _, vt = np.linalg.svd(rotation)
    return u @ vt


def select_views(
    *,
    index: Index,
    viewset: dict[str, Any],
    masks: dict[str, Any],
    cameras: dict[str, Any],
    data_root: Path,
    output_root: Path,
) -> Selection:
    """Apply the §3.1 selection rules in index order."""
    viewset_rows = {row["image_name"]: row for row in viewset.get("views", [])}
    mask_rows = {row["image_name"]: row for row in masks.get("views", [])}
    camera_rows = {row["image_name"]: row for row in cameras.get("views", [])}

    selection = Selection(views=[], original_ids=[], considered=len(index.views))
    for view in index.views:
        name = view.image_name
        row = viewset_rows.get(name)
        if row is None:
            selection.drop("not_in_viewset", name)
            continue
        if row.get("excluded"):
            selection.excluded.append(name)
            selection.drop("held_out", name)
            continue
        if not row.get("active", True):
            selection.drop(f"inactive:{row.get('drop_reason') or 'unknown'}", name)
            continue
        camera_row = camera_rows.get(name)
        if camera_row is None or not camera_row.get("registered"):
            selection.drop("unregistered", name)
            continue
        mask_row = mask_rows.get(name) or {}
        state = mask_row.get("mask_state")
        if state not in USABLE_MASK_STATES:
            selection.drop("no_mask", name)
            continue
        image_abs = data_root / Path(view.image_path)
        mask_rel = mask_row.get("mask_path")
        mask_abs = (output_root / str(mask_rel)) if mask_rel else None
        if not image_abs.is_file():
            selection.drop("missing_image", name)
            continue
        if mask_abs is None or not mask_abs.is_file():
            selection.drop("missing_mask", name)
            continue

        selection.views.append(
            View(
                view_id=len(selection.views),  # dense 0..N-1; the original id is kept below
                image_id=int(camera_row.get("image_id", view.view_id + 1)),
                camera_id=int(camera_row["camera_id"]),
                image_name=name,
                image_path=image_abs,
                mask_path=mask_abs,
                width=int(view.width),
                height=int(view.height),
                R_wc=_stabilise_rotation(np.asarray(camera_row["R_wc"], dtype=np.float64)),
                t_wc=np.asarray(camera_row["t_wc"], dtype=np.float64),
                mask_area_ratio=float(mask_row.get("area_ratio") or 0.0),
                mask_state=MaskState(str(state)),
                quality=float(view.quality),
            )
        )
        selection.original_ids.append(view.view_id)
    return selection


def _verify_poses(views: list[View], sparse_dir: Path | None) -> dict[str, Any]:
    """Check the JSON poses against the COLMAP model's camera centres (catches a transposed R).

    A transposed rotation is still a valid rotation matrix, so orthonormality checks cannot see it;
    the camera centre can. When ``pycolmap`` or the model is unavailable the check is skipped and
    that fact is recorded — never silently claimed as passed.
    """
    if sparse_dir is None:
        return {"checked": False, "reason": "no sparse model"}
    try:
        import pycolmap  # type: ignore[import-not-found]
    except Exception:
        return {"checked": False, "reason": "pycolmap not installed"}

    try:
        reconstruction = pycolmap.Reconstruction(str(sparse_dir))
    except Exception as exc:
        raise StageError(
            f"sparse model at {sparse_dir} cannot be read by pycolmap: {exc}",
            detail="the backend would fail on it too; re-run `obj3d cameras`",
        ) from exc
    centres = []
    problems: list[str] = []
    for view in views:
        image = reconstruction.find_image_with_name(view.image_name)
        if image is None:
            continue
        centre = image.projection_center
        expected = np.asarray(centre() if callable(centre) else centre, dtype=np.float64)
        centres.append(expected)
        got = view.camera_center
        tolerance = 1e-6 * max(1.0, float(np.linalg.norm(expected)))
        if float(np.linalg.norm(got - expected)) > tolerance:
            problems.append(
                f"{view.image_name}: JSON centre {np.round(got, 4).tolist()} vs COLMAP "
                f"{np.round(expected, 4).tolist()}"
            )
    if problems:
        raise StageError(
            "camera pose check failed: camera_models.json disagrees with the COLMAP model "
            "(a transposed R_wc shows up exactly like this)",
            detail="; ".join(problems[:4]),
        )
    return {"checked": True, "views": len(centres)}


def build_input(
    cfg: Config,
    ctx: RunContext,
    *,
    backend_name: str,
    min_views: int | None = None,
    limit: int | None = None,
    extra_config: dict[str, Any] | None = None,
) -> tuple[ReconstructionInput, Selection, dict[str, Any]]:
    output_root = ctx.output_root
    index = ctx.load_index()
    viewset = _read_json(output_root / "datasets" / "viewset.json", "viewset.json")
    masks = _read_json(output_root / "masks" / "masks.json", "masks.json")
    cameras = _read_json(output_root / "cameras" / "camera_models.json", "camera_models.json")
    data_root = ctx.data_root()

    selection = select_views(
        index=index,
        viewset=viewset,
        masks=masks,
        cameras=cameras,
        data_root=data_root,
        output_root=output_root,
    )
    if limit:
        selection.views = selection.views[: int(limit)]
        selection.original_ids = selection.original_ids[: int(limit)]

    threshold = int(min_views if min_views is not None else cfg.get("reconstruction.min_views", 3))
    if len(selection.views) < threshold:
        raise StageError(
            f"only {len(selection.views)} usable views for reconstruction "
            f"(reconstruction.min_views={threshold})",
            detail="; ".join(f"{reason}: {count}" for reason, count in selection.counts.items())
            or "no drops",
        )

    intrinsics: dict[int, Intrinsics] = {}
    for view in selection.views:
        if view.camera_id in intrinsics:
            continue
        match = next(
            row
            for row in cameras["views"]
            if int(row["camera_id"]) == view.camera_id
        )
        K = np.asarray(match["K"], dtype=np.float64)
        distortion = [float(v) for v in match.get("distortion") or []]
        intrinsics[view.camera_id] = Intrinsics(
            camera_id=view.camera_id,
            model=str(match.get("model") or "PINHOLE"),
            width=int(match["width"]),
            height=int(match["height"]),
            params=colmap_params(str(match.get("model") or ""), K, distortion),
            K=K,
            distortion=tuple(distortion),
        )

    sparse_dir = _sparse_model_dir(output_root)
    backend_config = dict(cfg.section("reconstruction"))
    if extra_config:
        _deep_update(backend_config, extra_config)
    aliases = normalise_mesh_method(backend_config)
    backend_config["min_views"] = threshold

    dataset = DatasetMetadata(
        dataset_name=index.dataset,
        scene_dir=data_root,
        manifest_path=output_root / "datasets" / "manifest.json",
        index_path=output_root / "datasets" / "index.json",
        camera_report_path=output_root / "cameras" / "report.json",
        focal_priors={
            v.image_name: float(v.focal_prior_px)
            for v in index.views
            if v.focal_prior_px and v.image_name in {s.image_name for s in selection.views}
        },
    )
    reconc_input = ReconstructionInput(
        dataset=dataset,
        image_dir=data_root,
        mask_dir=output_root / "masks",
        views=tuple(selection.views),
        cameras=intrinsics,
        extrinsic_convention=ExtrinsicConvention.WORLD_TO_CAM,
        scale=ScaleStatus.UNSCALED,
        metres_per_unit=1.0,
        work_dir=output_root / "reconstructions" / backend_name / "work",
        config=backend_config,
        sparse_model_dir=sparse_dir,
        seed=int(cfg.get("run.seed", 0)),
    )
    plan = {
        "backend": backend_name,
        "contract_version": CONTRACT_VERSION,
        "views": [
            {"view_id": int(v.view_id), "index_view_id": int(original), "image_name": v.image_name}
            for v, original in zip(selection.views, selection.original_ids)
        ],
        "excluded": list(selection.excluded),
        "considered": selection.considered,
        "selected": len(selection.views),
        "dropped": selection.counts,
        "sparse_model_dir": str(sparse_dir) if sparse_dir else None,
        "pose_check": _verify_poses(selection.views, sparse_dir),
        "config_aliases": aliases,
    }
    return reconc_input, selection, plan


def normalise_mesh_method(config: dict[str, Any]) -> dict[str, str]:
    """Accept ``mesh.method=delaunay`` as the dense Delaunay method (task/CLI shorthand).

    The backend's closed set is ``poisson|delaunay_dense|delaunay_sparse|advancing_front|auto``;
    the alias is resolved here, before the backend sees it, and recorded in the plan so the
    run is traceable.
    """
    mesh = config.get("mesh")
    if isinstance(mesh, dict) and str(mesh.get("method", "")).lower() == "delaunay":
        mesh["method"] = "delaunay_dense"
        return {"mesh.method": "delaunay -> delaunay_dense"}
    return {}


def _deep_update(target: dict[str, Any], patch: dict[str, Any]) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


def run_backend(
    cfg: Config,
    ctx: RunContext,
    *,
    backend_name: str,
    force: bool = False,
    limit: int | None = None,
    extra_config: dict[str, Any] | None = None,
) -> StageResult:
    load_backends()
    try:
        backend = get_backend(backend_name)
    except BackendUnavailable as exc:
        raise EnvironmentProblem(str(exc)) from exc

    reconc_input, selection, plan = build_input(
        cfg, ctx, backend_name=backend_name, limit=limit, extra_config=extra_config
    )
    out_root = ctx.out("reconstructions", backend_name)
    out_root.mkdir(parents=True, exist_ok=True)
    run_path = out_root / "run.json"
    previous = read_json(run_path) if run_path.is_file() else {}
    if previous.get("status") == "complete" and not force:
        ctx.logger.info(STAGE, "skip", "previous run complete; use --force to rerun")
        return StageResult(
            stage=STAGE,
            status="skipped",
            outputs=[Path(p) for p in (previous.get("result", {}).get("mesh"),) if p],
            message="cached (use --force to rerun)",
        )

    atomic_write_json(
        run_path,
        {
            "schema_version": 1,
            "status": "running",
            "backend": backend_name,
            "backend_version": getattr(backend, "version", None),
            "contract_version": CONTRACT_VERSION,
            "config_hash": ctx.config_hash,
            "plan": plan,
        },
    )
    ctx.logger.info(
        STAGE,
        "start",
        f"{len(selection.views)} views -> {backend_name}",
        dropped=plan["dropped"],
        sparse_model_dir=plan["sparse_model_dir"],
    )

    with Meter() as meter:
        try:
            result: ReconstructionResult = backend.run(reconc_input)
        except ReconstructionError as exc:
            atomic_write_json(
                run_path,
                {
                    "schema_version": 1,
                    "status": "failed",
                    "backend": backend_name,
                    "error": f"{type(exc).__name__}: {exc}",
                    "plan": plan,
                },
            )
            raise StageError(f"reconstruction backend failed: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - reported with its type, never swallowed
            atomic_write_json(
                run_path,
                {
                    "schema_version": 1,
                    "status": "failed",
                    "backend": backend_name,
                    "error": f"{type(exc).__name__}: {exc}",
                    "plan": plan,
                },
            )
            raise StageError(f"reconstruction crashed: {type(exc).__name__}: {exc}") from exc
    result.validate()

    # The backend owns its stats.json/metadata.json; the runner adds the stage fields (§8.2) and
    # keeps their numbers under ``backend_stats`` instead of overwriting them.
    backend_stats_path = out_root / "stats.json"
    backend_stats = read_json(backend_stats_path) if backend_stats_path.is_file() else {}
    stage_stats = build_stats(
        stage=STAGE,
        status="ok",
        meter=meter,
        counters={
            "backend": backend_name,
            "views": len(selection.views),
            "considered": selection.considered,
            "num_points": int(result.stats.num_points),
            "num_vertices": int(result.stats.num_vertices),
            "num_faces": int(result.stats.num_faces),
            "texture_count": int(result.stats.texture_count),
            "texture_pixels": int(result.stats.texture_pixels),
            "backend_runtime_s": result.stats.runtime_s,
            "backend_peak_rss_mb": result.stats.peak_rss_mb,
            "backend_peak_vram_mb": result.stats.peak_vram_mb,
            "dropped": sum(selection.counts.values()),
            **{f"drop_{k}": v for k, v in selection.counts.items()},
        },
        views_used=[v.image_name for v in selection.views],
        views_excluded=list(selection.excluded),
        run_id=ctx.run_id,
        config_hash=ctx.config_hash,
    )
    stage_stats["backend_stats"] = backend_stats
    write_stats(backend_stats_path, stage_stats)

    completed = {
        "schema_version": 1,
        "status": "complete",
        "backend": backend_name,
        "backend_version": result.backend_version,
        "contract_version": result.contract_version,
        "config_hash": ctx.config_hash,
        "plan": plan,
        "result": {
            "mesh": str(result.mesh_path) if result.mesh_path else None,
            "point_cloud": str(result.point_cloud_path) if result.point_cloud_path else None,
            "textures": [str(p) for p in result.texture_paths],
            "auxiliary": [str(p) for p in result.auxiliary_paths],
            "warnings": list(result.warnings),
            "metadata_keys": sorted(result.metadata.keys()),
        },
    }
    atomic_write_json(run_path, completed)
    ctx.write_run_manifest(
        {
            "reconstruct": {
                "views_used": [v.image_name for v in selection.views],
                "views_excluded": list(selection.excluded),
            }
        },
        index=ctx.load_index(),
    )
    ctx.logger.info(
        STAGE,
        "done",
        f"{result.stats.num_faces} faces, {result.stats.num_points} points, "
        f"{len(result.texture_paths)} texture(s)",
    )
    outputs = [run_path, backend_stats_path]
    if result.mesh_path:
        outputs.append(result.mesh_path)
    return StageResult(
        stage=STAGE,
        status="ok",
        outputs=outputs,
        stats=stage_stats,
        message=(
            f"{len(selection.views)} views -> {result.stats.num_faces} faces, "
            f"{result.stats.num_points} points"
        ),
    )
