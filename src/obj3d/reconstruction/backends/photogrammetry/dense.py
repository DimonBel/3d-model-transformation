"""COLMAP dense stage: patch-match stereo + masked stereo fusion.

Command construction is separated from execution so the 4 GB-safe flags can be
unit-tested without a GPU. Mask semantics are in :mod:`masks`; this module only
points COLMAP at the undistorted consumer masks.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from obj3d.reconstruction.base import ReconstructionError, ReconstructionInput

from .io_utils import ply_counts
from .runner import CommandLog

log = logging.getLogger(__name__)


@dataclass(slots=True)
class DenseResult:
    dense_dir: Path
    depth_mode: str
    depth_map_count: int
    expected_depth_maps: int
    fused_ply: Path
    fused_points: int
    fusion_retry: bool
    patch_match_log: CommandLog
    fusion_log: CommandLog
    source_mode: str
    depth_range_mode: str
    warnings: list[str]


def _depth_args(dense_cfg: Mapping[str, object]) -> list[str]:
    args: list[str] = []
    depth_min = dense_cfg.get("depth_min")
    depth_max = dense_cfg.get("depth_max")
    if depth_min is not None and depth_max is not None:
        args += ["--PatchMatchStereo.depth_min", f"{float(depth_min):.9g}"]
        args += ["--PatchMatchStereo.depth_max", f"{float(depth_max):.9g}"]
    return args


def build_patch_match_argv(
    binary: str | Path,
    dense_dir: Path,
    dense_cfg: Mapping[str, object],
    *,
    depth_range: tuple[float, float] | None,
    use_explicit_depth: bool,
) -> list[str]:
    """4 GB-safe PatchMatch command. Every knob comes from config."""
    argv = [
        str(binary),
        "patch_match_stereo",
        "--workspace_path",
        str(dense_dir),
        "--workspace_format",
        "COLMAP",
        "--PatchMatchStereo.max_image_size",
        str(int(dense_cfg["max_image_size"])),
        "--PatchMatchStereo.gpu_index",
        str(dense_cfg["gpu_index"]),
        "--PatchMatchStereo.window_radius",
        str(int(dense_cfg["window_radius"])),
        "--PatchMatchStereo.window_step",
        str(int(dense_cfg["window_step"])),
        "--PatchMatchStereo.sigma_spatial",
        f"{float(dense_cfg['sigma_spatial']):.9g}",
        "--PatchMatchStereo.sigma_color",
        f"{float(dense_cfg['sigma_color']):.9g}",
        "--PatchMatchStereo.num_samples",
        str(int(dense_cfg["num_samples"])),
        "--PatchMatchStereo.ncc_sigma",
        f"{float(dense_cfg['ncc_sigma']):.9g}",
        "--PatchMatchStereo.min_triangulation_angle",
        f"{float(dense_cfg['min_triangulation_angle']):.9g}",
        "--PatchMatchStereo.incident_angle_sigma",
        f"{float(dense_cfg['incident_angle_sigma']):.9g}",
        "--PatchMatchStereo.num_iterations",
        str(int(dense_cfg["num_iterations"])),
        "--PatchMatchStereo.geom_consistency",
        "1" if dense_cfg["geom_consistency"] else "0",
        "--PatchMatchStereo.filter",
        "1" if dense_cfg["filter"] else "0",
        "--PatchMatchStereo.filter_min_ncc",
        f"{float(dense_cfg['filter_min_ncc']):.9g}",
        "--PatchMatchStereo.filter_min_triangulation_angle",
        f"{float(dense_cfg['filter_min_triangulation_angle']):.9g}",
        "--PatchMatchStereo.filter_min_num_consistent",
        str(int(dense_cfg["filter_min_num_consistent"])),
        "--PatchMatchStereo.cache_size",
        str(int(dense_cfg["cache_size"])),
        "--PatchMatchStereo.num_threads",
        str(int(dense_cfg.get("num_threads", -1))),
    ]
    if use_explicit_depth and depth_range is not None:
        lo, hi = depth_range
        argv += ["--PatchMatchStereo.depth_min", f"{lo:.9g}"]
        argv += ["--PatchMatchStereo.depth_max", f"{hi:.9g}"]
    return argv


def build_fusion_argv(
    binary: str | Path,
    dense_dir: Path,
    fused_ply: Path,
    mask_dir: Path,
    dense_cfg: Mapping[str, object],
    *,
    depth_mode: str,
    min_num_pixels: int | None = None,
) -> list[str]:
    fusion = dense_cfg["fusion"]
    return [
        str(binary),
        "stereo_fusion",
        "--workspace_path",
        str(dense_dir),
        "--workspace_format",
        "COLMAP",
        "--input_type",
        depth_mode,
        "--output_type",
        "PLY",
        "--output_path",
        str(fused_ply),
        "--StereoFusion.mask_path",
        str(mask_dir),
        "--StereoFusion.max_image_size",
        str(int(dense_cfg["max_image_size"])),
        "--StereoFusion.min_num_pixels",
        str(int(fusion["min_num_pixels"] if min_num_pixels is None else min_num_pixels)),
        "--StereoFusion.max_num_pixels",
        str(int(fusion["max_num_pixels"])),
        "--StereoFusion.max_traversal_depth",
        str(int(fusion["max_traversal_depth"])),
        "--StereoFusion.max_reproj_error",
        f"{float(fusion['max_reproj_error']):.9g}",
        "--StereoFusion.max_depth_error",
        f"{float(fusion['max_depth_error']):.9g}",
        "--StereoFusion.max_normal_error",
        f"{float(fusion['max_normal_error']):.9g}",
        "--StereoFusion.check_num_images",
        str(int(fusion["check_num_images"])),
        "--StereoFusion.cache_size",
        str(int(fusion["cache_size"])),
        "--StereoFusion.use_cache",
        "1" if fusion.get("use_cache") else "0",
        "--StereoFusion.num_threads",
        str(int(dense_cfg.get("num_threads", -1))),
    ]


def _write_cfg(path: Path, pairs: Sequence[tuple[str, Sequence[str]]]) -> None:
    lines: list[str] = []
    for ref, sources in pairs:
        lines.append(ref)
        lines.append(",".join(sources))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rewrite_patch_match_cfg(
    dense_dir: Path,
    inp: ReconstructionInput,
    mode: str,
    *,
    neighbors: int,
    have_points: bool,
    min_angle_deg: float = 1.0,
) -> tuple[str, list[str]]:
    """Rewrite ``stereo/patch-match.cfg`` for deterministic source selection.

    ``__auto__`` needs shared sparse tracks. When the input has none, the config
    from ``image_undistorter`` would contain only ``__auto__`` and PatchMatch
    would skip every image ("no source images"). ``all`` and ``nearest`` do not.
    """
    warnings: list[str] = []
    cfg_path = dense_dir / "stereo" / "patch-match.cfg"
    names = {view.view_id: view.image_name for view in inp.views}
    effective = mode
    if mode == "auto":
        effective = "model" if have_points else ("all" if len(inp.views) <= 12 else "nearest")
    if effective == "model":
        if cfg_path.is_file():
            text = cfg_path.read_text(encoding="utf-8")
            # image_undistorter writes ref/source pairs; a ref with no source is broken.
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if not have_points:
                warnings.append("source_images=model requested but the input has no 3D points")
                effective = "all"
            elif len(lines) < 2 * len(inp.views):
                warnings.append("patch-match.cfg is incomplete; rewriting source selection")
                effective = "all"
            else:
                return effective, warnings
        else:
            warnings.append("patch-match.cfg missing; rewriting source selection")
            effective = "all"
    pairs: list[tuple[str, Sequence[str]]] = []
    if effective == "all":
        for view in inp.views:
            pairs.append((names[view.view_id], ["__all__"]))
    elif effective == "nearest":
        centres = np.array([view.camera_center for view in inp.views], dtype=np.float64)
        for i, view in enumerate(inp.views):
            distances = np.linalg.norm(centres - centres[i], axis=1)
            order = np.argsort(distances)
            chosen: list[str] = []
            for j in order:
                if int(j) == i:
                    continue
                # baseline / depth proxy: distance between centres. Skip degenerate pairs.
                if distances[j] <= 1e-9:
                    continue
                chosen.append(names[inp.views[int(j)].view_id])
                if len(chosen) >= max(1, neighbors):
                    break
            if not chosen:
                chosen = ["__all__"]
            pairs.append((names[view.view_id], chosen))
    else:  # pragma: no cover - guarded by config validation
        raise ReconstructionError(f"unknown source_images mode {mode!r}")
    _write_cfg(cfg_path, pairs)
    return effective, warnings


def _count_depth_maps(dense_dir: Path, mode: str, expected_names: Sequence[str]) -> int:
    suffix = "geometric" if mode == "geometric" else "photometric"
    directory = dense_dir / "stereo" / "depth_maps"
    if not directory.is_dir():
        return 0
    present = sum(1 for name in expected_names if (directory / f"{name}.{suffix}.bin").is_file())
    return present


def run_dense(
    inp: ReconstructionInput,
    *,
    dense_dir: Path,
    mask_dir: Path,
    binary: Path,
    runner,
    dense_cfg: Mapping[str, object],
    have_points: bool,
    all_views_have_points: bool = True,
    seeded_depth_range: tuple[float, float] | None = None,
) -> DenseResult:
    warnings: list[str] = []
    source_mode, source_warnings = rewrite_patch_match_cfg(
        dense_dir,
        inp,
        str(dense_cfg.get("source_images", "auto")),
        neighbors=int(dense_cfg.get("source_neighbors", 20)),
        have_points=have_points,
    )
    warnings.extend(source_warnings)

    depth_mode_cfg = str(dense_cfg.get("depth_range", "auto"))
    use_explicit_depth = False
    depth_range = seeded_depth_range
    if depth_mode_cfg == "custom":
        use_explicit_depth = True
        depth_range = (float(dense_cfg["depth_min"]), float(dense_cfg["depth_max"]))
    elif depth_mode_cfg == "global":
        use_explicit_depth = True
    elif depth_mode_cfg == "auto":
        # Per-view ranges from real SfM tracks are better. If the input had no
        # points, or some view has no track, one global range is the only safe
        # option (COLMAP would otherwise pass depth_min/max = -1).
        use_explicit_depth = not (have_points and all_views_have_points)
    elif depth_mode_cfg == "model":
        if not (have_points and all_views_have_points):
            warnings.append(
                "dense.depth_range=model requested but not every view has a sparse track; "
                "using the global seed/import range"
            )
            use_explicit_depth = True
    if use_explicit_depth and depth_range is None:
        raise ReconstructionError(
            "dense.depth_range requested explicit depths but no sparse/seed points exist; "
            "supply sparse.source or a seed-capable mask set"
        )

    patch_argv = build_patch_match_argv(
        binary,
        dense_dir,
        dense_cfg,
        depth_range=depth_range,
        use_explicit_depth=use_explicit_depth,
    )
    patch_log = runner.run(patch_argv, label="patch_match_stereo")

    depth_mode = "geometric" if dense_cfg["geom_consistency"] else "photometric"
    expected = [view.image_name for view in inp.views]
    depth_count = _count_depth_maps(dense_dir, depth_mode, expected)
    if depth_count == 0:
        raise ReconstructionError(
            "patch_match_stereo produced no depth maps; see "
            f"{patch_log.stderr_path}"
        )
    if depth_count < len(expected):
        warnings.append(
            f"only {depth_count}/{len(expected)} depth maps were produced; missing views "
            "cannot contribute fused points"
        )

    fused = dense_dir / "fused.ply"
    fusion_argv = build_fusion_argv(
        binary, dense_dir, fused, mask_dir, dense_cfg, depth_mode=depth_mode
    )
    fusion_log = runner.run(fusion_argv, label="stereo_fusion")
    fused_points = ply_counts(fused)[0] if fused.is_file() else 0
    retried = False
    if fused_points == 0 and dense_cfg["fusion"].get("retry_single_view", True):
        warnings.append(
            "stereo_fusion produced 0 points with min_num_pixels="
            f"{dense_cfg['fusion']['min_num_pixels']}; retrying with 1 (single-view, no "
            "cross-view consistency) to keep a point cloud"
        )
        fusion_argv = build_fusion_argv(
            binary,
            dense_dir,
            fused,
            mask_dir,
            dense_cfg,
            depth_mode=depth_mode,
            min_num_pixels=1,
        )
        fusion_log = runner.run(fusion_argv, label="stereo_fusion_retry_min1")
        fused_points = ply_counts(fused)[0] if fused.is_file() else 0
        retried = True
    if fused_points == 0:
        raise ReconstructionError(
            "stereo_fusion produced 0 points even with min_num_pixels=1; masks/cameras/depth "
            f"maps are inconsistent. See {fusion_log.stderr_path}"
        )

    return DenseResult(
        dense_dir=dense_dir,
        depth_mode=depth_mode,
        depth_map_count=depth_count,
        expected_depth_maps=len(expected),
        fused_ply=fused,
        fused_points=fused_points,
        fusion_retry=retried,
        patch_match_log=patch_log,
        fusion_log=fusion_log,
        source_mode=source_mode,
        depth_range_mode=(
            "explicit_global" if use_explicit_depth else "colmap_per_view_sparse"
        ),
        warnings=warnings,
    )
