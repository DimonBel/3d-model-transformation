"""Run an alternative COLMAP meshing configuration on an **existing** dense workspace.

The pipeline's config hash includes the mesh settings, so asking ``obj3d reconstruct`` for a second
mesh would clear and re-run dense stereo. This script instead reuses ``work/dense`` from the run
that already exists, so the two meshes are compared on exactly the same fused cloud.

    python scripts/alt_mesh.py --output output/iter2_coverage --method delaunay_dense
    python scripts/alt_mesh.py --output output/iter2_coverage --method poisson --trim 4.0

Outputs (next to the backend's own artefacts):
    alt_<tag>.ply          + alt_textured_<tag>.obj/.mtl/.png
    alt_<tag>.json         measured topology (via scripts/mesh_report.measure)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from obj3d.reconstruction.backends.photogrammetry.texture import (  # noqa: E402
    _parse_ascii_textured_ply,
    _write_obj_mtl,
)
from scripts.mesh_report import measure  # noqa: E402


def _colmap(cfg_path: Path | None) -> Path:
    if cfg_path is not None and cfg_path.is_file():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        value = (data.get("cameras") or {}).get("binaries", {}).get("colmap")
        if value:
            return Path(str(value))
    candidate = REPO / "tools" / "colmap" / "bin" / "colmap.exe"
    if candidate.is_file():
        return candidate
    return Path("colmap")


def _run(argv: list[str]) -> None:
    argv = [str(a) for a in argv]
    print("+", " ".join(argv))
    result = subprocess.run(argv, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(
            f"command failed ({result.returncode}): {result.stdout[-1500:]}\n{result.stderr[-3000:]}"
        )
    if result.stdout.strip():
        print(result.stdout.strip()[-1200:])


def _texture(binary: Path, dense: Path, mesh: Path, out_dir: Path, texture_cfg: dict) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    _run(
        [
            binary, "mesh_texturer",
            "--workspace_path", dense,
            "--input_path", mesh,
            "--output_path", out_dir,
            "--output_type", "TXT",
            "--MeshTextureMapping.min_cos_normal_angle", f"{float(texture_cfg['min_cos_normal_angle']):.9g}",
            "--MeshTextureMapping.min_visible_vertices", str(int(texture_cfg["min_visible_vertices"])),
            "--MeshTextureMapping.view_selection_smoothing_iterations",
            str(int(texture_cfg["view_selection_smoothing_iterations"])),
            "--MeshTextureMapping.atlas_patch_padding", str(int(texture_cfg["atlas_patch_padding"])),
            "--MeshTextureMapping.inpaint_radius", str(int(texture_cfg["inpaint_radius"])),
            "--MeshTextureMapping.apply_color_correction",
            "1" if texture_cfg.get("apply_color_correction", True) else "0",
            "--MeshTextureMapping.color_correction_regularization",
            f"{float(texture_cfg['color_correction_regularization']):.9g}",
            "--MeshTextureMapping.texture_scale_factor",
            f"{float(texture_cfg['texture_scale_factor']):.9g}",
        ]
    )
    textured_ply = out_dir / "mesh.ply"
    atlas = out_dir / "texture.png"
    if not textured_ply.is_file() or not atlas.is_file():
        raise SystemExit("mesh_texturer produced no mesh.ply/texture.png")
    parsed = _parse_ascii_textured_ply(textured_ply)
    obj = out_dir / "textured.obj"
    mtl = out_dir / "textured.mtl"
    png = out_dir / "texture.png"
    _write_obj_mtl(parsed, obj_path=obj, mtl_path=mtl, texture_name=png.name)
    return {"obj": str(obj), "png": str(png), "atlas_size": _image_size(png)}


def _image_size(path: Path) -> list[int]:
    from PIL import Image

    with Image.open(path) as image:
        return [int(image.size[0]), int(image.size[1])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", default="photogrammetry")
    parser.add_argument("--method", choices=["poisson", "delaunay_dense", "delaunay_sparse"], required=True)
    parser.add_argument("--trim", type=float, default=None, help="Poisson trim (default 4.0)")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--no-texture", action="store_true")
    args = parser.parse_args()

    root = args.output.resolve()
    recon = root / "reconstructions" / args.backend
    work = recon / "work"
    dense = work / "dense"
    if not (dense / "fused.ply").is_file() and not (dense / "stereo" / "depth_maps").is_dir():
        raise SystemExit(f"no reusable dense workspace at {dense}; run reconstruct first")

    cfg_path = REPO / "configs" / "reconstruction" / "photogrammetry.yaml"
    backend_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    binary = _colmap(REPO / "configs" / "default.yaml")
    tag = args.tag or (f"poisson_trim{args.trim:g}" if args.method == "poisson" else args.method)
    mesh = recon / f"alt_{tag}.ply"
    if args.method == "poisson":
        trim = 4.0 if args.trim is None else args.trim
        _run(
            [
                binary, "poisson_mesher",
                "--input_path", dense / "fused.ply",
                "--output_path", mesh,
                "--PoissonMeshing.depth", "9",
                "--PoissonMeshing.trim", f"{trim:.9g}",
                "--PoissonMeshing.point_weight", "1",
                "--PoissonMeshing.color", "1",
            ]
        )
    elif args.method == "delaunay_dense":
        _run(
            [
                binary, "delaunay_mesher",
                "--input_path", dense,
                "--input_type", "dense",
                "--output_path", mesh,
                "--DelaunayMeshing.max_proj_dist", "2.0",
                "--DelaunayMeshing.max_depth_dist", "0.05",
            ]
        )
    else:
        sparse = root / "cameras" / "sparse" / "0"
        _run(
            [
                binary, "delaunay_mesher",
                "--input_path", sparse,
                "--input_type", "sparse",
                "--output_path", mesh,
                "--DelaunayMeshing.max_proj_dist", "2.0",
                "--DelaunayMeshing.max_depth_dist", "0.05",
            ]
        )
    if not mesh.is_file():
        raise SystemExit(f"mesher did not write {mesh}")
    summary = measure(mesh)
    summary["method_config"] = {"method": args.method, "trim": args.trim}
    if not args.no_texture:
        summary["texture_run"] = _texture(
            binary, dense, mesh, work / f"textured_alt_{tag}", backend_cfg.get("texture") or {}
        )
    out_json = recon / f"alt_{tag}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
