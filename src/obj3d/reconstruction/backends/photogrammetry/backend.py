"""Mask-aware COLMAP photogrammetry backend (P1 default).

Command chain::

    write COLMAP text model (cameras/images/points3D from ReconstructionInput)
    image_undistorter (masks, same remap) ------> masks_undistorted/<image>.png
    image_undistorter (images) -----------------> dense/{images,sparse}
    patch_match_stereo (max_image_size 1600, geom_consistency off, num_samples 5)
    stereo_fusion --StereoFusion.mask_path masks_undistorted
    poisson_mesher (trim retry) / delaunay_mesher fallback
    mesh_texturer (uses undistorted images) ----> textured PLY + texture.png
    convert to OBJ + MTL + PNG, write stats/metadata

Inputs are never modified: images are hard-linked (or copied) into a staging
directory, masks are copied into mask-only workspaces. Every command is logged by
:class:`~.runner.CommandRunner`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from obj3d.profiling.meter import Meter
from obj3d.reconstruction.base import (
    CONTRACT_VERSION,
    ReconstructionError,
    ReconstructionInput,
    ReconstructionResult,
    ReconstructionStats,
    register_backend,
)

from .config import ResolvedConfig, resolve_config
from .dense import DenseResult, run_dense
from .io_utils import ply_counts, read_ply_vertices
from .masks import (
    fused_points_inside_masks,
    mask_smoke_gate,
    prepare_undistorted_masks,
    read_mask,
)
from .mesh import MeshResult, run_meshing
from .model_io import (
    ImportedSparse,
    SparsePoint,
    ensure_text_model,
    import_sparse_model,
    validate_sparse_model,
    write_model,
)
from .runner import CommandRunner, colmap_version, find_colmap_binary, require_colmap
from .seed import SeedResult, seed_from_masks
from .texture import TextureResult, run_texturing

log = logging.getLogger(__name__)

BACKEND_VERSION = "0.1.0"
_KNOWN_SUBDIRS = (
    "sparse_input",
    "sparse_txt",
    "images_in",
    "masks_input",
    "masks_model",
    "dense_masks",
    "masks_undistorted",
    "dense",
    "mesh",
    "textured",
    "logs",
)


@register_backend
class PhotogrammetryBackend:
    """COLMAP PatchMatch photogrammetry with mask-restricted fusion."""

    name = "photogrammetry"
    version = BACKEND_VERSION
    # Dense needs CUDA, but the backend offers a sparse + Delaunay CPU path.
    requires_gpu = False
    consumes_masks = True

    def __init__(self) -> None:
        self._last_config: ResolvedConfig | None = None

    # -- availability --------------------------------------------------------------
    def is_available(self) -> tuple[bool, str]:
        try:
            binary = find_colmap_binary(None)
            if binary is None:
                return False, (
                    "COLMAP executable not found; set photogrammetry.colmap.binary, "
                    "$COLMAP_BIN, or place it at tools/colmap/bin/colmap.exe"
                )
            version = colmap_version(str(binary))
            if version == "unknown":
                return False, f"{binary} exists but 'colmap --version' failed"
            return True, f"COLMAP {version} at {binary}"
        except Exception as exc:  # pragma: no cover - availability must never raise
            return False, f"availability check failed: {type(exc).__name__}: {exc}"

    # -- entry point ---------------------------------------------------------------
    def run(self, inp: ReconstructionInput) -> ReconstructionResult:
        cfg = resolve_config(inp.config)
        self._last_config = cfg
        self._validate_input(inp, cfg)
        binary = require_colmap(cfg.get("colmap.binary"))
        out_dir = Path(inp.work_dir).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        work = Path(inp.work_dir)
        for name in _KNOWN_SUBDIRS:
            (work / name).mkdir(parents=True, exist_ok=True)
        runner = CommandRunner(work / "logs")
        runner.colmap_binary = binary  # used by ensure_text_model/import helpers
        runner.jsonl_path.unlink(missing_ok=True)
        version = colmap_version(str(binary))
        warnings: list[str] = list(cfg.warnings)

        with Meter() as meter:
            try:
                result = self._run_pipeline(
                    inp,
                    cfg,
                    binary=binary,
                    version=version,
                    work=work,
                    out_dir=out_dir,
                    runner=runner,
                    warnings=warnings,
                    meter=meter,
                )
            except Exception as exc:
                self._write_failure(out_dir, exc, runner, cfg)
                raise
        return result

    # -- validation ----------------------------------------------------------------
    @staticmethod
    def _validate_input(inp: ReconstructionInput, cfg: ResolvedConfig) -> None:
        if inp.contract_version != CONTRACT_VERSION:
            raise ReconstructionError(
                f"backend speaks contract {CONTRACT_VERSION}, input is {inp.contract_version}"
            )
        if inp.sparse_model_dir is not None and not Path(inp.sparse_model_dir).is_dir():
            raise ReconstructionError(
                f"input.sparse_model_dir is not a directory: {inp.sparse_model_dir}"
            )
        if len(inp.views) < 2:
            raise ReconstructionError(
                f"photogrammetry needs at least 2 views, got {len(inp.views)}"
            )
        if str(cfg.get("dense.enabled", True)) and len(inp.views) < 2:
            raise ReconstructionError("dense photogrammetry needs at least 2 registered views")
        seen_names: set[str] = set()
        for view in inp.views:
            if view.image_name in seen_names:
                raise ReconstructionError(f"duplicate image_name {view.image_name!r}")
            seen_names.add(view.image_name)
            if not Path(view.image_path).is_file():
                raise ReconstructionError(f"view {view.view_id}: image not found: {view.image_path}")
            if not Path(view.mask_path).is_file():
                raise ReconstructionError(f"view {view.view_id}: mask not found: {view.mask_path}")
            if view.width <= 0 or view.height <= 0:
                raise ReconstructionError(f"view {view.view_id}: invalid size")
            # Read once: catches wrong shape/polarity before any GPU work.
            read_mask(Path(view.mask_path), expected=(view.width, view.height))

    # -- pipeline ------------------------------------------------------------------
    def _run_pipeline(
        self,
        inp: ReconstructionInput,
        cfg: ResolvedConfig,
        *,
        binary: Path,
        version: str,
        work: Path,
        out_dir: Path,
        runner: CommandRunner,
        warnings: list[str],
        meter: Meter,
    ) -> ReconstructionResult:
        self._reset_if_signature_changed(inp, cfg, work)
        sparse_dir = work / "sparse_input"
        images_in = work / "images_in"

        # 1. sparse points: input sparse model -> legacy config/heuristic -> mask seed
        imported, seed, sparse_source, sparse_detail, sparse_notes = self._resolve_sparse(
            inp, cfg, runner, work
        )
        warnings.extend(sparse_notes)
        points: list[SparsePoint] = imported.points if imported is not None else []
        if seed is not None:
            points = seed.points
        if not points:
            raise ReconstructionError(
                "no sparse points available: supply input.sparse_model_dir (stage-5 COLMAP "
                "model) or a photogrammetry.sparse.model_dir / masks that overlap"
            )
        if len(points) < 2:
            raise ReconstructionError(f"only {len(points)} sparse/seed point; need at least 2")

        model = write_model(inp, sparse_dir, points=points)
        if imported is not None:
            warnings.extend(imported.warnings)

        # 2. stage original images (read-only inputs)
        self._stage_images(inp, images_in)

        have_points = model.points_written >= 2
        views_with_points = self._views_with_points(inp, points)
        all_views_have_points = len(views_with_points) == len(inp.views)
        global_depth = seed.global_depth_range if seed else self._global_depth_range(
            inp, points, tuple(cfg.get("sparse.seed.depth_margin", (0.5, 1.8)))
        )

        dense_enabled = bool(cfg.get("dense.enabled", True))
        dense_result: DenseResult | None = None
        mask_meta: dict[str, Any]
        mask_warnings: list[str] = []
        cpu_dense: Path | None = None
        cpu_fused: Path | None = None
        if dense_enabled:
            # 3. mask consumer copies (COLMAP's own remap)
            prep = prepare_undistorted_masks(
                inp,
                work_dir=work,
                runner=runner,
                binary=binary,
                colmap_cfg=cfg.get("colmap", {}),
                masks_cfg=cfg.get("masks", {}),
                max_image_size=int(cfg.get("dense.max_image_size")),
                camera_ids=model.camera_id_by_view,
            )
            mask_meta = prep.metadata
            mask_warnings.extend(prep.warnings)

            # 4. dense image workspace
            dense_dir = work / "dense"
            runner.run(
                [
                    str(binary),
                    "image_undistorter",
                    "--image_path",
                    str(images_in),
                    "--input_path",
                    str(sparse_dir),
                    "--output_path",
                    str(dense_dir),
                    "--output_type",
                    "COLMAP",
                    "--max_image_size",
                    str(int(cfg.get("dense.max_image_size"))),
                    "--num_threads",
                    str(int(cfg.get("colmap.threads", -1))),
                ],
                label="image_undistorter",
            )
            if not (dense_dir / "images").is_dir() or not (dense_dir / "sparse").is_dir():
                raise ReconstructionError(
                    f"image_undistorter did not create a COLMAP dense workspace at {dense_dir}"
                )

            # 5. patch-match + masked fusion
            dense_result = run_dense(
                inp,
                dense_dir=dense_dir,
                mask_dir=Path(mask_meta["fusion_mask_dir"]),
                binary=binary,
                runner=runner,
                dense_cfg=cfg.get("dense", {}),
                have_points=have_points,
                all_views_have_points=all_views_have_points,
                seeded_depth_range=global_depth,
            )
            warnings.extend(dense_result.warnings)
        else:
            mask_meta = {
                "method": "none_dense_disabled",
                "source": "canonical masks",
                "size": [int(inp.views[0].width), int(inp.views[0].height)],
                "polarity_verified": False,
            }
            warnings.append(
                "dense.enabled=false: sparse + advancing-front/Delaunay CPU fallback; no dense "
                "depth maps and no dense texture (ADR-001)"
            )
            # A CPU mesh still needs a COLMAP dense workspace for image paths and
            # camera bookkeeping. image_undistorter is CPU-only.
            cpu_dense = work / "dense_cpu"
            runner.run(
                [
                    str(binary),
                    "image_undistorter",
                    "--image_path",
                    str(images_in),
                    "--input_path",
                    str(sparse_dir),
                    "--output_path",
                    str(cpu_dense),
                    "--output_type",
                    "COLMAP",
                    "--max_image_size",
                    str(int(cfg.get("dense.max_image_size"))),
                    "--num_threads",
                    str(int(cfg.get("colmap.threads", -1))),
                ],
                label="image_undistorter_cpu",
            )
            cpu_fused = cpu_dense / "fused.ply"
            runner.run(
                [
                    str(binary),
                    "model_converter",
                    "--input_path",
                    str(sparse_dir),
                    "--output_path",
                    str(cpu_fused),
                    "--output_type",
                    "PLY",
                ],
                label="model_converter_sparse_points",
            )
            number_of_cpu_views = len(inp.views)
            log.info("CPU fallback: %d views, dense workspace at %s", number_of_cpu_views, cpu_dense)

        # 5b. post-fusion mask/camera smoke gate (hard). Inversion is area-preserving, so the
        # mask-prep area check cannot catch it; the fused cloud lands on the background instead of
        # the object and this ratio collapses. Abort BEFORE meshing/Poisson/isolate (review F3).
        mask_ratio: float | None = None
        mask_good = 0
        smoke_enabled = bool(cfg.get("dense.fusion.mask_smoke_test", True))
        smoke_min = float(cfg.get("dense.fusion.mask_smoke_min_ratio", 0.80))
        if dense_result is not None and smoke_enabled:
            try:
                xyz = read_ply_vertices(dense_result.fused_ply, max_points=20000)
                mask_ratio, mask_good = fused_points_inside_masks(
                    inp,
                    xyz,
                    None,
                    min_views=1,
                )
            except Exception as exc:  # pragma: no cover - diagnostics must not mask the real error
                warnings.append(f"mask smoke test could not run: {type(exc).__name__}: {exc}")
                mask_ratio = None
            gate = mask_smoke_gate(
                mask_ratio,
                min_ratio=smoke_min,
                fused_ply=dense_result.fused_ply,
                fusion_mask_dir=mask_meta.get("fusion_mask_dir"),
                mask_dir=inp.mask_dir,
            )
            mask_meta["polarity_verified"] = bool(gate.get("passed"))
            mask_meta["polarity_gate"] = gate

        # 6. meshing
        mesh_result: MeshResult | None = None
        mesh_cfg = dict(cfg.get("mesh", {}))
        mesh_dense = dense_result.dense_dir if dense_result else cpu_dense
        mesh_fused = dense_result.fused_ply if dense_result else cpu_fused
        if not dense_enabled:
            mesh_cfg["method"] = "advancing_front"
        try:
            mesh_result = run_meshing(
                binary=binary,
                runner=runner,
                cfg=mesh_cfg,
                dense_dir=mesh_dense,
                fused_ply=mesh_fused,
                sparse_model_dir=sparse_dir,
                work_dir=work / "mesh",
            )
            warnings.extend(mesh_result.warnings)
        except ReconstructionError as exc:
            warnings.append(f"meshing failed: {exc}")
            if not dense_enabled:
                warnings.append("CPU fallback returned the sparse point cloud without a mesh")
            else:
                warnings.append("returning the point cloud only")
            log.warning("meshing failed: %s", exc)

        # 7. copy point cloud and geometry mesh into the backend output dir
        points_path = out_dir / "points.ply"
        if dense_result is not None:
            shutil.copyfile(dense_result.fused_ply, points_path)
        elif cpu_fused is not None and cpu_fused.is_file():
            shutil.copyfile(cpu_fused, points_path)
        else:
            runner.run(
                [
                    str(binary),
                    "model_converter",
                    "--input_path",
                    str(sparse_dir),
                    "--output_path",
                    str(points_path),
                    "--output_type",
                    "PLY",
                ],
                label="model_converter_points_ply",
            )
        if not points_path.is_file() or points_path.stat().st_size == 0:
            raise ReconstructionError(f"could not write point cloud {points_path}")

        mesh_path: Path | None = None
        vertices = faces = 0
        if mesh_result is not None:
            shutil.copyfile(mesh_result.mesh_path, out_dir / "mesh.ply")
            mesh_path = out_dir / "mesh.ply"
            vertices, faces = ply_counts(mesh_path)
            if faces <= 0:
                warnings.append("mesh has 0 faces and will not be reported")
                mesh_path = None

        # 8. texturing
        texture: TextureResult | None = None
        if dense_enabled and mesh_path is not None:
            texture = run_texturing(
                binary=binary,
                runner=runner,
                dense_dir=dense_result.dense_dir if dense_result else None,
                mesh_path=mesh_path,
                cfg=cfg.get("texture", {}),
                out_dir=out_dir,
                work_dir=work,
            )
            warnings.extend(texture.warnings)
        elif not dense_enabled:
            texture = TextureResult(status="disabled: cpu_light sparse+delaunay")
        elif mesh_path is None:
            texture = TextureResult(status="skipped: no mesh")

        warnings.extend(mask_warnings)
        if texture is not None and texture.status.startswith("failed"):
            warnings.append(f"texture stage: {texture.status}")
        if texture is not None and texture.png_path is None and dense_enabled:
            warnings.append("no texture atlas was produced")

        # 10. stats + metadata
        runtime = time.perf_counter() - meter.started_at
        peak_rss = max(
            [runner.peak_rss_mb or 0.0, meter.peak_rss_mb or 0.0, 0.0]
        ) or None
        peak_vram = max(
            [runner.peak_vram_mb or 0.0, meter.peak_vram_mb or 0.0, 0.0]
        ) or None
        num_points = dense_result.fused_points if dense_result else len(points)
        texture_count = texture.texture_count if texture else 0
        texture_pixels = texture.texture_pixels if texture else 0
        extra: dict[str, float] = {
            "views": float(len(inp.views)),
            "sparse_points": float(len(points)),
            "sparse_points_written": float(model.points_written),
            "fused_points": float(dense_result.fused_points if dense_result else 0),
            "depth_maps": float(dense_result.depth_map_count if dense_result else 0),
            "mask_area_ratio_source_mean": float(
                mask_meta.get("source_area_ratio_mean", 0.0) or 0.0
            ),
            "mask_area_ratio_undistorted_mean": float(
                mask_meta.get("undistorted_area_ratio_mean", 0.0) or 0.0
            ),
            "fused_points_inside_masks_ratio": float(mask_ratio or 0.0),
            "runtime_s": float(runtime),
        }
        for command in runner_commands(runner):
            label = str(command.get("label", "command"))
            duration = command.get("duration_s")
            if isinstance(duration, (int, float)):
                extra[f"cmd_{label}_s"] = float(duration)

        stats = ReconstructionStats(
            runtime_s=round(runtime, 3),
            peak_rss_mb=round(peak_rss, 1) if peak_rss else None,
            peak_vram_mb=round(peak_vram, 1) if peak_vram else None,
            num_points=int(num_points),
            num_vertices=int(vertices),
            num_faces=int(faces),
            texture_count=int(texture_count),
            texture_pixels=int(texture_pixels),
            backend_iters=None,
            extra={k: float(v) for k, v in extra.items()},
        )

        metadata: dict[str, Any] = {
            "backend": self.name,
            "backend_version": self.version,
            "contract_version": CONTRACT_VERSION,
            "colmap_version": version,
            "preset": cfg.preset,
            "preset_overrides": cfg.overrides,
            "effective_config": cfg.data,
            "scale": inp.scale,
            "metres_per_unit": inp.metres_per_unit,
            "masking": (
                "colmap_stereo_fusion (depth maps on the full undistorted frame; "
                "fusion restricted to masks; 1-3 px silhouette halo expected)"
                if dense_enabled
                else "none"
            ),
            "mask_undistort": mask_meta,
            "internal_resize": _internal_resize(inp, int(cfg.get("dense.max_image_size"))),
            "sparse_source": sparse_source,
            "sparse_source_detail": sparse_detail,
            "sparse_points": int(len(points)),
            "input_sparse_model_dir": str(inp.sparse_model_dir)
            if inp.sparse_model_dir is not None
            else None,
            "sparse_model_dir": str(work / "sparse_input"),
            "views_with_sparse_points": sorted(views_with_points),
            "seed_source": seed.source if seed is not None else None,
            "seed_centre": list(seed.centre) if seed is not None and seed.centre else None,
            "global_depth_range": list(global_depth) if global_depth else None,
            "dense": {
                "enabled": dense_enabled,
                "source_images": dense_result.source_mode if dense_result else None,
                "depth_range_mode": dense_result.depth_range_mode if dense_result else None,
                "depth_maps": dense_result.depth_map_count if dense_result else 0,
                "fusion_retry_min1": dense_result.fusion_retry if dense_result else False,
                "fused_points": dense_result.fused_points if dense_result else 0,
            },
            "mesh": {
                "method": mesh_result.method if mesh_result else None,
                "vertices": int(vertices),
                "faces": int(faces),
            },
            "texture": {
                "status": texture.status if texture else "not_run",
                "texture_pixels": int(texture_pixels),
                "image_source": "image_undistorter(original colour images); masks are never "
                "baked into the colour images",
                "uv_convention": {
                    "source": "colmap top-left normalized atlas UV",
                    "obj_flip_v": True,
                },
                "obj": str(texture.obj_path) if texture and texture.obj_path else None,
                "mtl": str(texture.mtl_path) if texture and texture.mtl_path else None,
                "png": str(texture.png_path) if texture and texture.png_path else None,
            },
            "fused_points_inside_masks": {
                "ratio": mask_ratio,
                "points_checked": mask_good,
                "min_views": 1,
            },
            "artefacts": {
                "mesh": str(mesh_path) if mesh_path else None,
                "points": str(points_path),
                "textured_obj": str(texture.obj_path) if texture and texture.obj_path else None,
                "textured_mtl": str(texture.mtl_path) if texture and texture.mtl_path else None,
                "textured_png": str(texture.png_path) if texture and texture.png_path else None,
            },
            "commands": runner_commands(runner),
            "work_dir": str(work),
            "output_dir": str(out_dir),
        }

        # dedupe/strip warnings
        warnings = _dedupe_warnings(warnings)
        if peak_vram and peak_vram > 3800:
            warnings.append(
                f"peak sampled VRAM {peak_vram:.0f} MiB is close to the 4 GB card limit; "
                "lower dense.max_image_size if the next run thrashes"
            )

        result = ReconstructionResult(
            backend=self.name,
            backend_version=self.version,
            success=True,
            stats=stats,
            metadata=_jsonable(metadata),
            warnings=warnings,
            point_cloud_path=points_path,
            mesh_path=mesh_path,
            texture_paths=(texture.png_path,) if texture and texture.png_path else (),
            cameras_path=None,
            contract_version=CONTRACT_VERSION,
        )
        if bool(cfg.get("output.write_stats", True)):
            _write_json(out_dir / "stats.json", _stats_dict(stats))
            _write_json(out_dir / "metadata.json", result.metadata)
        result.validate()
        return result

    # -- sparse sources ------------------------------------------------------------
    def _resolve_sparse(
        self,
        inp: ReconstructionInput,
        cfg: ResolvedConfig,
        runner: CommandRunner,
        work: Path,
    ) -> tuple[ImportedSparse | None, SeedResult | None, str, str, list[str]]:
        """Return ``(imported, seed, sparse_source, sparse_source_detail, warnings)``.

        ``sparse_source`` is exactly ``"input"`` (a COLMAP model whose points and
        tracks drive dense stereo) or ``"seed"`` (mask-ray fallback). When
        ``input.sparse_model_dir`` is set it is authoritative: an import failure or
        an image/pose/intrinsics mismatch is fatal, never a silent fallback to seed.
        """
        warnings: list[str] = []
        source = str(cfg.get("sparse.source", "auto")).lower()
        min_points = int(cfg.get("sparse.min_points", 10))

        if source in {"seed", "none"}:
            reason = "sparse.source=seed" if source == "seed" else "sparse.source=none"
            warnings.append(f"{reason}: mask-seeded points; no SfM model imported")
            return None, self._seed(inp, cfg), "seed", "seed:mask_triangulation", warnings

        # 1. Contract 1.2.0: the cameras stage's sparse model is authoritative.
        if inp.sparse_model_dir is not None:
            model_dir = Path(inp.sparse_model_dir)
            if not model_dir.is_dir():
                raise ReconstructionError(
                    f"input.sparse_model_dir is not a directory: {model_dir}"
                )
            validation_cfg = cfg.get("sparse.input_validation", {}) or {}
            try:
                text_dir = ensure_text_model(model_dir, work, runner)
                check = validate_sparse_model(
                    inp,
                    text_dir,
                    check_poses=bool(validation_cfg.get("check_poses", True)),
                    rotation_tolerance_deg=float(
                        validation_cfg.get("rotation_tolerance_deg", 0.06)
                    ),
                    translation_tolerance_rel=float(
                        validation_cfg.get("translation_tolerance_rel", 1e-3)
                    ),
                    intrinsic_tolerance_rel=float(
                        validation_cfg.get("intrinsic_tolerance_rel", 1e-2)
                    ),
                )
                imported = import_sparse_model(
                    text_dir, (view.image_name for view in inp.views)
                )
            except ReconstructionError as exc:
                raise ReconstructionError(
                    f"input.sparse_model_dir {model_dir} cannot be used: {exc}"
                ) from exc
            warnings.extend(check.warnings)
            if len(imported.points) < 2:
                raise ReconstructionError(
                    f"input.sparse_model_dir {model_dir} has {len(imported.points)} usable "
                    "point(s) on the input views; COLMAP dense stereo needs at least 2"
                )
            if len(imported.points) < min_points:
                warnings.append(
                    f"input sparse model has only {len(imported.points)} usable points "
                    f"(sparse.min_points={min_points}); using it anyway"
                )
            return imported, None, "input", f"input:{model_dir}", warnings

        # 2. Legacy explicit/heuristic sources: profiles and cameras stages that
        #    predate contract 1.2.0 still work, but the input field above wins.
        explicit = cfg.get("sparse.model_dir")
        candidates: list[tuple[Path, str]] = []
        if explicit:
            candidates.append((Path(explicit), "config"))
        if source in {"auto", "camera_report"}:
            base = Path(inp.dataset.camera_report_path).parent
            for rel in cfg.get("sparse.camera_report_candidates", []):
                candidates.append((base / str(rel), "camera_report"))
        # deduplicate while preserving order
        seen: set[str] = set()
        unique: list[tuple[Path, str]] = []
        for candidate, origin in candidates:
            key = str(candidate.resolve()) if candidate.exists() else str(candidate)
            if key not in seen:
                seen.add(key)
                unique.append((candidate, origin))

        for candidate, origin in unique:
            if not candidate.is_dir():
                continue
            try:
                text_dir = ensure_text_model(candidate, work, runner)
                imported = import_sparse_model(text_dir, (v.image_name for v in inp.views))
            except ReconstructionError as exc:
                if origin == "config":
                    raise
                warnings.append(f"sparse model {candidate} could not be imported: {exc}")
                continue
            if len(imported.points) >= min_points:
                return imported, None, "input", f"{origin}:{candidate}", warnings
            message = (
                f"sparse model {candidate} has only {len(imported.points)} points "
                f"(min_points={min_points})"
            )
            if source in {"config", "camera_report"}:
                warnings.append(f"{message}; falling back to mask seeding")
            else:
                warnings.append(f"{message}; using mask seeding")
        if source == "config":
            raise ReconstructionError(
                "sparse.source=config but no usable sparse model was found; set "
                "photogrammetry.sparse.model_dir to a COLMAP model directory"
            )
        warnings.append(
            "input.sparse_model_dir is None and no usable config/camera-report model "
            "was found; using mask-seeded points"
        )
        return None, self._seed(inp, cfg), "seed", "seed:mask_triangulation", warnings

    @staticmethod
    def _seed(inp: ReconstructionInput, cfg: ResolvedConfig) -> SeedResult:
        seed_cfg = cfg.get("sparse.seed", {})
        return seed_from_masks(
            inp,
            grid=int(seed_cfg.get("grid", 3)),
            min_angle_deg=float(seed_cfg.get("min_angle_deg", 1.0)),
            max_angle_deg=float(seed_cfg.get("max_angle_deg", 75.0)),
            min_baseline_ratio=float(seed_cfg.get("min_baseline_ratio", 0.02)),
            depth_margin=tuple(seed_cfg.get("depth_margin", (0.5, 1.8))),
        )

    @staticmethod
    def _views_with_points(inp: ReconstructionInput, points: list[SparsePoint]) -> set[int]:
        by_name = {view.image_name: view.view_id for view in inp.views}
        covered: set[int] = set()
        for point in points:
            for obs in point.observations:
                view_id = by_name.get(obs.image_name)
                if view_id is not None:
                    covered.add(view_id)
        return covered

    @staticmethod
    def _global_depth_range(
        inp: ReconstructionInput,
        points: list[SparsePoint],
        margin: tuple[float, float],
    ) -> tuple[float, float] | None:
        by_name = {view.image_name: view for view in inp.views}
        depths: list[float] = []
        for point in points:
            X = np.asarray(point.xyz, dtype=np.float64)
            for obs in point.observations:
                view = by_name.get(obs.image_name)
                if view is None:
                    continue
                depth = float(view.R_wc[2] @ X + view.t_wc[2])
                if depth > 0.0:
                    depths.append(depth)
        if not depths:
            return None
        median = float(np.median(depths))
        return (max(median * float(margin[0]), 1e-6), max(median * float(margin[1]), median * 1e-3))

    # -- staging -------------------------------------------------------------------
    @staticmethod
    def _stage_images(inp: ReconstructionInput, images_in: Path) -> None:
        images_in.mkdir(parents=True, exist_ok=True)
        for view in inp.views:
            source = Path(view.image_path)
            destination = images_in / view.image_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.stat().st_size == source.stat().st_size:
                if destination.stat().st_mtime >= source.stat().st_mtime:
                    continue
            try:
                if destination.exists():
                    destination.unlink()
                os.link(source, destination)
            except OSError:
                shutil.copyfile(source, destination)

    # -- resume safety -------------------------------------------------------------
    def _reset_if_signature_changed(
        self, inp: ReconstructionInput, cfg: ResolvedConfig, work: Path
    ) -> None:
        signature = _run_signature(inp, cfg)
        path = work / "run_signature.json"
        previous = None
        if path.is_file():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                previous = None
        if previous is not None and previous.get("signature") != signature:
            for name in ("sparse_input", "sparse_txt", "dense", "masks_input", "masks_model",
                         "dense_masks", "masks_undistorted", "mesh", "textured", "dense_cpu"):
                shutil.rmtree(work / name, ignore_errors=True)
            for name in ("mesh.ply", "points.ply", "textured.obj", "textured.mtl",
                         "textured.png", "metadata.json", "stats.json", "failure.json"):
                (work.parent / name).unlink(missing_ok=True)
            log.info("inputs/config changed; cleared cached COLMAP work directories")
        _write_json(path, {"signature": signature})

    # -- failure -------------------------------------------------------------------
    @staticmethod
    def _write_failure(
        out_dir: Path, exc: Exception, runner: CommandRunner | None, cfg: ResolvedConfig
    ) -> None:
        payload = {
            "backend": "photogrammetry",
            "backend_version": BACKEND_VERSION,
            "success": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "preset": cfg.preset,
            "commands": runner_commands(runner) if runner is not None else [],
        }
        try:
            _write_json(out_dir / "failure.json", _jsonable(payload))
        except OSError:  # pragma: no cover - best effort diagnostics
            pass


# ---------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------
def runner_commands(runner: CommandRunner | None) -> list[dict[str, Any]]:
    if runner is None:
        return []
    path = runner.jsonl_path
    if not path.is_file():
        return []
    commands: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            commands.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return commands


def _stats_dict(stats: ReconstructionStats) -> dict[str, Any]:
    return {
        "runtime_s": stats.runtime_s,
        "peak_rss_mb": stats.peak_rss_mb,
        "peak_vram_mb": stats.peak_vram_mb,
        "num_points": stats.num_points,
        "num_vertices": stats.num_vertices,
        "num_faces": stats.num_faces,
        "texture_count": stats.texture_count,
        "texture_pixels": stats.texture_pixels,
        "backend_iters": stats.backend_iters,
        "extra": dict(stats.extra),
    }


def _run_signature(inp: ReconstructionInput, cfg: ResolvedConfig) -> str:
    payload = {
        "contract_version": inp.contract_version,
        "views": [
            {
                "view_id": view.view_id,
                "image_id": view.image_id,
                "name": view.image_name,
                "path": str(view.image_path),
                "mtime": Path(view.image_path).stat().st_mtime if Path(view.image_path).is_file() else 0.0,
                "size": Path(view.image_path).stat().st_size if Path(view.image_path).is_file() else 0,
                "w": view.width,
                "h": view.height,
                "R": np.asarray(view.R_wc).round(9).tolist(),
                "t": np.asarray(view.t_wc).round(9).tolist(),
                "mask": str(view.mask_path),
                "mask_mtime": Path(view.mask_path).stat().st_mtime
                if Path(view.mask_path).is_file()
                else 0.0,
                "mask_size": Path(view.mask_path).stat().st_size
                if Path(view.mask_path).is_file()
                else 0,
            }
            for view in inp.views
        ],
        "cameras": {
            str(cid): {
                "model": intr.model,
                "w": intr.width,
                "h": intr.height,
                "params": list(intr.params),
            }
            for cid, intr in inp.cameras.items()
        },
        "sparse_model": _model_stamp(inp.sparse_model_dir),
        "config": cfg.data,
    }
    return hashlib.sha256(json.dumps(_jsonable(payload), sort_keys=True).encode()).hexdigest()


def _model_stamp(model_dir: Path | None) -> dict[str, Any] | None:
    """Path + file sizes/mtimes of an input sparse model, for the resume signature."""
    if model_dir is None:
        return None
    directory = Path(model_dir)
    stamp: dict[str, Any] = {"path": str(directory)}
    files: dict[str, dict[str, float | int]] = {}
    for name in (
        "cameras.bin",
        "images.bin",
        "points3D.bin",
        "cameras.txt",
        "images.txt",
        "points3D.txt",
    ):
        path = directory / name
        if path.is_file():
            stat = path.stat()
            files[name] = {"size": stat.st_size, "mtime": round(stat.st_mtime, 6)}
    if files:
        stamp["files"] = files
    return stamp


def _internal_resize(inp: ReconstructionInput, max_image_size: int) -> dict[str, Any] | None:
    if max_image_size <= 0:
        return None
    largest = max(max(view.width, view.height) for view in inp.views)
    if largest <= max_image_size:
        return None
    return {
        "method": "colmap_image_undistorter",
        "max_image_size": int(max_image_size),
        "source_size": [int(max(view.width for view in inp.views)),
                        int(max(view.height for view in inp.views))],
        "note": "per-image scale = min(max_image_size/width, max_image_size/height); "
                "masks receive the same remap and resize",
    }


def _dedupe_warnings(warnings: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for warning in warnings:
        text = str(warning).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)
