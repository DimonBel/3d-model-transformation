"""Texture stage: COLMAP ``mesh_texturer`` -> OBJ + MTL + PNG.

COLMAP 4.2.1's ``mesh_texturer`` writes ``<out>/mesh.ply`` (per-face ``texcoord``
lists) and ``<out>/texture.png``. The OBJ/MTL pair required by the project is
produced here: each triangle gets its own three ``v``/``vt`` entries, so the
per-face UVs survive without a vertex-welding pass that could merge UV seams.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from obj3d.reconstruction.base import ReconstructionError

from .runner import CommandError


@dataclass(slots=True)
class TextureResult:
    status: str
    obj_path: Path | None = None
    mtl_path: Path | None = None
    png_path: Path | None = None
    textured_ply: Path | None = None
    texture_pixels: int = 0
    texture_count: int = 0
    vertices: int = 0
    faces: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ParsedTexturedPly:
    vertices: np.ndarray
    faces: np.ndarray
    face_uvs: np.ndarray  # (F, 3, 2)
    texture_file: str | None


def _texturer_argv(
    binary: Path,
    dense_dir: Path,
    mesh: Path,
    out_dir: Path,
    cfg: Mapping[str, object],
) -> list[str]:
    return [
        str(binary),
        "mesh_texturer",
        "--workspace_path",
        str(dense_dir),
        "--input_path",
        str(mesh),
        "--output_path",
        str(out_dir),
        "--output_type",
        "TXT",
        "--MeshTextureMapping.min_cos_normal_angle",
        f"{float(cfg['min_cos_normal_angle']):.9g}",
        "--MeshTextureMapping.min_visible_vertices",
        str(int(cfg["min_visible_vertices"])),
        "--MeshTextureMapping.view_selection_smoothing_iterations",
        str(int(cfg["view_selection_smoothing_iterations"])),
        "--MeshTextureMapping.atlas_patch_padding",
        str(int(cfg["atlas_patch_padding"])),
        "--MeshTextureMapping.inpaint_radius",
        str(int(cfg["inpaint_radius"])),
        "--MeshTextureMapping.apply_color_correction",
        "1" if cfg.get("apply_color_correction", True) else "0",
        "--MeshTextureMapping.color_correction_regularization",
        f"{float(cfg['color_correction_regularization']):.9g}",
        "--MeshTextureMapping.texture_scale_factor",
        f"{float(cfg['texture_scale_factor']):.9g}",
    ]


def _parse_ascii_textured_ply(path: Path) -> ParsedTexturedPly:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        end = lines.index("end_header")
    except ValueError as exc:
        raise ReconstructionError(f"textured PLY {path} has no end_header") from exc
    vertex_count = face_count = 0
    texture_file: str | None = None
    has_texcoord = False
    for line in lines[:end]:
        stripped = line.strip()
        if stripped.startswith("comment TextureFile "):
            texture_file = stripped.split(" ", 2)[2].strip()
        elif stripped.startswith("element vertex "):
            vertex_count = int(stripped.split()[2])
        elif stripped.startswith("element face "):
            face_count = int(stripped.split()[2])
        elif "texcoord" in stripped:
            has_texcoord = True
    if face_count <= 0:
        raise ReconstructionError(f"textured PLY {path} has no faces")
    payload = lines[end + 1 :]
    if len(payload) < vertex_count + face_count:
        raise ReconstructionError(
            f"textured PLY {path} is truncated ({len(payload)} payload lines for "
            f"{vertex_count} vertices + {face_count} faces)"
        )
    vertices = np.empty((vertex_count, 3), dtype=np.float64)
    for i in range(vertex_count):
        tokens = payload[i].split()
        if len(tokens) < 3:
            raise ReconstructionError(f"textured PLY {path}: bad vertex line {i}")
        vertices[i] = (float(tokens[0]), float(tokens[1]), float(tokens[2]))
    faces = np.empty((face_count, 3), dtype=np.int64)
    face_uvs = np.empty((face_count, 3, 2), dtype=np.float64)
    for i in range(face_count):
        tokens = payload[vertex_count + i].split()
        if len(tokens) < 4 or int(tokens[0]) != 3:
            raise ReconstructionError(f"textured PLY {path}: bad face line {i}")
        faces[i] = (int(tokens[1]), int(tokens[2]), int(tokens[3]))
        if has_texcoord:
            if len(tokens) < 11 or int(tokens[4]) != 6:
                raise ReconstructionError(
                    f"textured PLY {path}: face {i} must carry 6 texcoords"
                )
            face_uvs[i] = np.asarray(tokens[5:11], dtype=np.float64).reshape(3, 2)
        else:
            face_uvs[i] = 0.0
    return ParsedTexturedPly(vertices, faces, face_uvs, texture_file)


def _write_obj_mtl(
    parsed: ParsedTexturedPly,
    *,
    obj_path: Path,
    mtl_path: Path,
    texture_name: str,
) -> None:
    uv = parsed.face_uvs.copy()
    # COLMAP's atlas UVs are normalized with a top-left origin (image convention).
    # OBJ/glTF convention is bottom-left, so flip V.
    uv[..., 1] = 1.0 - uv[..., 1]
    np.clip(uv, 0.0, 1.0, out=uv)

    obj_path.parent.mkdir(parents=True, exist_ok=True)
    with obj_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# obj3d photogrammetry textured mesh (COLMAP 4.2.1 mesh_texturer)\n")
        handle.write(f"mtllib {mtl_path.name}\n")
        handle.write("usemtl material_0\n")
        for face_idx, face in enumerate(parsed.faces):
            for k in range(3):
                x, y, z = parsed.vertices[face[k]]
                u, v = uv[face_idx, k]
                handle.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
                handle.write(f"vt {u:.9g} {v:.9g}\n")
        for face_idx in range(len(parsed.faces)):
            a = 3 * face_idx + 1
            handle.write(f"f {a}/{a} {a + 1}/{a + 1} {a + 2}/{a + 2}\n")

    mtl_path.write_text(
        "\n".join(
            [
                "# obj3d photogrammetry material",
                "newmtl material_0",
                "Ka 1.000 1.000 1.000",
                "Kd 1.000 1.000 1.000",
                "Ks 0.000 0.000 0.000",
                "d 1.0",
                "illum 1",
                f"map_Kd {texture_name}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def run_texturing(
    *,
    binary: Path,
    runner,
    dense_dir: Path | None,
    mesh_path: Path,
    cfg: Mapping[str, object],
    out_dir: Path,
    work_dir: Path,
) -> TextureResult:
    if not cfg.get("enabled", True):
        return TextureResult(status="disabled")
    if dense_dir is None:
        return TextureResult(
            status="skipped: no dense workspace", warnings=["no dense workspace for texturing"]
        )
    texture_dir = work_dir / "textured"
    texture_dir.mkdir(parents=True, exist_ok=True)
    try:
        runner.run(
            _texturer_argv(binary, dense_dir, mesh_path, texture_dir, cfg),
            label="mesh_texturer",
        )
    except CommandError as exc:
        return TextureResult(
            status=f"failed: {exc}",
            warnings=[f"mesh_texturer failed: {exc}"],
        )
    textured_ply = texture_dir / "mesh.ply"
    atlas = texture_dir / "texture.png"
    if not textured_ply.is_file() or not atlas.is_file():
        return TextureResult(
            status="failed: missing output",
            warnings=[f"mesh_texturer finished but {textured_ply} / {atlas} is missing"],
        )
    if atlas.stat().st_size == 0:
        return TextureResult(
            status="failed: empty texture",
            warnings=["mesh_texturer wrote an empty texture.png"],
        )
    try:
        with Image.open(atlas) as image:
            width, height = image.size
            pixels = int(width) * int(height)
            if int(cfg.get("max_texture_pixels", 0)) > 0 and pixels > int(
                cfg["max_texture_pixels"]
            ):
                raise ReconstructionError(
                    f"texture atlas {width}x{height} exceeds texture.max_texture_pixels"
                )
    except OSError as exc:
        return TextureResult(
            status=f"failed: unreadable atlas ({exc})",
            warnings=[f"could not read texture atlas: {exc}"],
        )

    try:
        parsed = _parse_ascii_textured_ply(textured_ply)
    except ReconstructionError as exc:
        return TextureResult(
            status=f"failed: {exc}", warnings=[f"could not parse textured PLY: {exc}"]
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "textured.png"
    obj_path = out_dir / "textured.obj"
    mtl_path = out_dir / "textured.mtl"
    shutil.copyfile(atlas, png_path)
    _write_obj_mtl(parsed, obj_path=obj_path, mtl_path=mtl_path, texture_name=png_path.name)
    warnings: list[str] = []
    if not np.all(np.isfinite(parsed.face_uvs)):
        warnings.append("texture atlas contains non-finite UVs; OBJ may render incorrectly")
    return TextureResult(
        status="ok",
        obj_path=obj_path,
        mtl_path=mtl_path,
        png_path=png_path,
        textured_ply=textured_ply,
        texture_pixels=pixels,
        texture_count=1,
        vertices=int(len(parsed.vertices)),
        faces=int(len(parsed.faces)),
        warnings=warnings,
    )
