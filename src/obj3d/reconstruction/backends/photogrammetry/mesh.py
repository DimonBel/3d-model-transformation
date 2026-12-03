"""Meshing stage: Poisson (dense) with Delaunay fallbacks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from obj3d.reconstruction.base import ReconstructionError

from .io_utils import ply_counts
from .runner import CommandError


@dataclass(slots=True)
class MeshResult:
    mesh_path: Path
    method: str
    vertices: int
    faces: int
    warnings: list[str] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)


def _poisson_argv(
    binary: Path, fused: Path, out: Path, cfg: Mapping[str, object], *, trim: float
) -> list[str]:
    return [
        str(binary),
        "poisson_mesher",
        "--input_path",
        str(fused),
        "--output_path",
        str(out),
        "--PoissonMeshing.depth",
        str(int(cfg["poisson_depth"])),
        "--PoissonMeshing.trim",
        f"{float(trim):.9g}",
        "--PoissonMeshing.point_weight",
        f"{float(cfg['poisson_point_weight']):.9g}",
        "--PoissonMeshing.color",
        "1" if cfg.get("poisson_color", True) else "0",
    ]


def run_poisson(
    binary: Path, fused: Path, out: Path, cfg: Mapping[str, object], runner
) -> tuple[Path, list[str], list[str]]:
    warnings: list[str] = []
    commands: list[str] = []
    trim = float(cfg["poisson_trim"])
    log = runner.run(
        _poisson_argv(binary, fused, out, cfg, trim=trim), label="poisson_mesher"
    )
    commands.append(log.label)
    faces = ply_counts(out)[1] if out.is_file() else 0
    if faces == 0 and trim > 0.0 and cfg.get("retry_trim_zero", True):
        warnings.append(
            f"poisson_mesher with trim={trim:g} produced 0 faces; retrying with trim=0 "
            "(small or close-range point clouds can be trimmed away)"
        )
        log = runner.run(
            _poisson_argv(binary, fused, out, cfg, trim=0.0), label="poisson_mesher_trim0"
        )
        commands.append(log.label)
        faces = ply_counts(out)[1] if out.is_file() else 0
    return out, warnings, commands


def run_delaunay_dense(
    binary: Path, dense_dir: Path, out: Path, runner, *, max_proj_dist: float = 2.0,
    max_depth_dist: float = 0.05,
) -> Path:
    log = runner.run(
        [
            str(binary),
            "delaunay_mesher",
            "--input_path",
            str(dense_dir),
            "--input_type",
            "dense",
            "--output_path",
            str(out),
            "--DelaunayMeshing.max_proj_dist",
            f"{max_proj_dist:g}",
            "--DelaunayMeshing.max_depth_dist",
            f"{max_depth_dist:g}",
        ],
        label="delaunay_mesher_dense",
    )
    if not out.is_file():
        raise ReconstructionError(f"delaunay_mesher did not write {out}: {log.stderr_tail}")
    return out


def run_delaunay_sparse(
    binary: Path,
    sparse_model_dir: Path,
    out: Path,
    runner,
    *,
    max_proj_dist: float = 2.0,
    max_depth_dist: float = 0.05,
) -> Path:
    log = runner.run(
        [
            str(binary),
            "delaunay_mesher",
            "--input_path",
            str(sparse_model_dir),
            "--input_type",
            "sparse",
            "--output_path",
            str(out),
            "--DelaunayMeshing.max_proj_dist",
            f"{max_proj_dist:g}",
            "--DelaunayMeshing.max_depth_dist",
            f"{max_depth_dist:g}",
        ],
        label="delaunay_mesher_sparse",
    )
    if not out.is_file():
        raise ReconstructionError(
            f"delaunay_mesher (sparse) did not write {out}: {log.stderr_tail}"
        )
    return out


def run_advancing_front(
    binary: Path,
    dense_dir: Path,
    out: Path,
    runner,
    *,
    max_edge_length: float = 1.0,
) -> Path:
    """CGAL advancing-front mesher on a dense workspace with a ``fused.ply``.

    This is the CPU fallback when ``delaunay_mesher`` cannot handle a very small
    sparse cloud. It uses undistorted images only for visibility; no depth maps
    are required.
    """
    log = runner.run(
        [
            str(binary),
            "advancing_front_mesher",
            "--input_path",
            str(dense_dir),
            "--output_path",
            str(out),
            "--AdvancingFrontMeshing.max_edge_length",
            f"{max_edge_length:g}",
            "--AdvancingFrontMeshing.visibility_filtering",
            "1",
            "--AdvancingFrontMeshing.visibility_post_filtering",
            "1",
        ],
        label="advancing_front_mesher",
    )
    if not out.is_file():
        raise ReconstructionError(
            f"advancing_front_mesher did not write {out}: {log.stderr_tail}"
        )
    return out


def maybe_simplify(
    binary: Path, mesh: Path, target_faces: int, runner
) -> tuple[Path, list[str]]:
    warnings: list[str] = []
    if target_faces <= 0 or not mesh.is_file():
        return mesh, warnings
    vertices, faces = ply_counts(mesh)
    if faces <= target_faces or faces == 0:
        return mesh, warnings
    ratio = max(0.01, min(0.999, target_faces / float(faces)))
    simplified = mesh.with_name(mesh.stem + "_simplified.ply")
    runner.run(
        [
            str(binary),
            "mesh_simplifier",
            "--input_path",
            str(mesh),
            "--output_path",
            str(simplified),
            "--MeshSimplification.target_face_ratio",
            f"{ratio:.9g}",
            "--MeshSimplification.interpolate_colors",
            "1",
        ],
        label="mesh_simplifier",
    )
    if simplified.is_file() and ply_counts(simplified)[1] > 0:
        warnings.append(
            f"mesh simplified from {faces} to {ply_counts(simplified)[1]} faces "
            f"(target {target_faces})"
        )
        return simplified, warnings
    warnings.append("mesh_simplifier produced no usable mesh; keeping the unsimplified mesh")
    return mesh, warnings


def run_meshing(
    *,
    binary: Path,
    runner,
    cfg: Mapping[str, object],
    dense_dir: Path | None,
    fused_ply: Path | None,
    sparse_model_dir: Path,
    work_dir: Path,
) -> MeshResult:
    """Run the configured mesh method with explicit, recorded fallbacks."""
    method = str(cfg.get("method", "auto")).lower()
    warnings: list[str] = []
    commands: list[str] = []
    mesh = work_dir / "mesh_raw.ply"

    if method == "auto":
        method = "poisson" if fused_ply is not None else "delaunay_sparse"

    if method == "poisson":
        if fused_ply is None or dense_dir is None:
            warnings.append("poisson requested but no dense fused cloud exists; using sparse Delaunay")
            method = "delaunay_sparse"
        else:
            try:
                mesh, poisson_warnings, poisson_commands = run_poisson(
                    binary, fused_ply, mesh, cfg, runner
                )
                warnings.extend(poisson_warnings)
                commands.extend(poisson_commands)
                if ply_counts(mesh)[1] == 0 and dense_dir is not None:
                    warnings.append("Poisson produced 0 faces; trying dense Delaunay")
                    method = "delaunay_dense"
            except CommandError as exc:
                warnings.append(f"poisson_mesher failed ({exc}); trying dense Delaunay")
                method = "delaunay_dense"

    if method == "delaunay_dense":
        if dense_dir is None:
            warnings.append("dense Delaunay requested but no dense workspace exists")
            method = "delaunay_sparse"
        else:
            mesh = work_dir / "mesh_delaunay_dense.ply"
            try:
                run_delaunay_dense(
                    binary,
                    dense_dir,
                    mesh,
                    runner,
                    max_proj_dist=float(cfg.get("delaunay_max_proj_dist", 2.0)),
                    max_depth_dist=float(cfg.get("delaunay_max_depth_dist", 0.05)),
                )
                commands.append("delaunay_mesher_dense")
            except CommandError as exc:
                warnings.append(f"dense Delaunay failed ({exc}); trying sparse Delaunay")
                method = "delaunay_sparse"

    if method == "delaunay_sparse":
        mesh = work_dir / "mesh_delaunay_sparse.ply"
        run_delaunay_sparse(
            binary,
            sparse_model_dir,
            mesh,
            runner,
            max_proj_dist=float(cfg.get("delaunay_max_proj_dist", 2.0)),
            max_depth_dist=float(cfg.get("delaunay_max_depth_dist", 0.05)),
        )
        commands.append("delaunay_mesher_sparse")

    if method == "advancing_front":
        if dense_dir is None:
            raise ReconstructionError("advancing_front_mesher needs an undistorted dense workspace")
        mesh = work_dir / "mesh_advancing_front.ply"
        run_advancing_front(
            binary,
            dense_dir,
            mesh,
            runner,
            max_edge_length=float(cfg.get("advancing_front_max_edge_length", 1.0)),
        )
        commands.append("advancing_front_mesher")

    if not mesh.is_file():
        raise ReconstructionError(f"meshing produced no file ({method})")
    vertices, faces = ply_counts(mesh)
    if faces <= 0:
        raise ReconstructionError(
            f"meshing produced a mesh with 0 faces ({method}); see the command logs"
        )
    mesh, simplify_warnings = maybe_simplify(
        binary, mesh, int(cfg.get("simplify_target_faces", 0)), runner
    )
    warnings.extend(simplify_warnings)
    vertices, faces = ply_counts(mesh)
    return MeshResult(
        mesh_path=mesh,
        method=method,
        vertices=vertices,
        faces=faces,
        warnings=warnings,
        commands=commands,
    )
