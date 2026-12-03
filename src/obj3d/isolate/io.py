"""Mesh I/O for isolation: keep the texture atlas and UVs, write the isolated artefacts.

The backend's textured OBJ is the input of record: it carries the atlas and per-vertex UVs, so
filtering *faces* and compacting the mesh preserves them exactly. No re-unwrap happens here; if it
ever does, the caller must set ``texture.reprojected: true``.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

from ..export.mesh import material_image


@dataclass(slots=True)
class TexturedMesh:
    mesh: trimesh.Trimesh
    texture: Image.Image | None
    source: Path
    has_uv: bool

    @property
    def faces(self) -> int:
        return int(len(self.mesh.faces))


def load_textured(path: Path) -> TexturedMesh:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    loaded = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(loaded, trimesh.Trimesh):  # pragma: no cover - defensive
        raise ValueError(f"{path} did not load as a single mesh")
    texture = material_image(getattr(loaded.visual, "material", None))
    uv = getattr(loaded.visual, "uv", None)
    has_uv = uv is not None and len(uv) == len(loaded.vertices)
    if texture is not None and not has_uv:
        texture = None
    return TexturedMesh(mesh=loaded, texture=texture, source=path, has_uv=has_uv)


def subset_faces(mesh: trimesh.Trimesh, keep_faces: np.ndarray) -> trimesh.Trimesh:
    """Keep the given faces, compact vertices, preserve UVs/material."""
    keep = np.asarray(keep_faces, dtype=bool)
    result = mesh.copy()
    result.update_faces(keep)
    result.remove_unreferenced_vertices()
    return result


def write_ply(mesh: trimesh.Trimesh, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = mesh.export(file_type="ply")
    path.write_bytes(bytes(payload))
    return path


def write_obj_triplet(
    mesh: trimesh.Trimesh,
    texture: Image.Image | None,
    out_dir: Path,
    *,
    stem: str,
    texture_name: str,
) -> dict[str, Path]:
    """Write ``<stem>.obj`` + ``<stem>.mtl`` + ``<texture_name>`` (UVs preserved)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    uv = None
    if texture is not None:
        uv = getattr(mesh.visual, "uv", None)
        uv = np.asarray(uv, dtype=np.float64) if uv is not None else None
        if uv is None or len(uv) != len(vertices):
            texture = None
            uv = None

    lines = [f"# obj3d isolated mesh ({len(faces)} faces)", f"mtllib {stem}.mtl" if texture else "# untextured", "o object"]
    for v in vertices:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    if uv is not None:
        for t in uv:  # trimesh stores UVs top-left origin; OBJ is bottom-left
            lines.append(f"vt {t[0]:.6f} {1.0 - t[1]:.6f}")
    for n in normals:
        lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    if texture:
        lines.append("usemtl material_0")
    for face in faces:
        if uv is not None:
            lines.append("f " + " ".join(f"{i + 1}/{i + 1}/{i + 1}" for i in face))
        else:
            lines.append("f " + " ".join(f"{i + 1}//{i + 1}" for i in face))
    written = {"obj": out_dir / f"{stem}.obj"}
    written["obj"].write_text("\n".join(lines) + "\n", encoding="ascii")
    if texture is not None:
        mtl = out_dir / f"{stem}.mtl"
        mtl.write_text(
            "\n".join(
                [
                    "# obj3d isolated mesh",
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
            encoding="ascii",
        )
        written["mtl"] = mtl
        stream = BytesIO()
        texture.convert("RGB").save(stream, format="PNG")
        image_path = out_dir / texture_name
        image_path.write_bytes(stream.getvalue())
        written["texture"] = image_path
    return written


def bounds(mesh: trimesh.Trimesh) -> dict[str, Any]:
    if len(mesh.vertices) == 0:  # pragma: no cover - defensive
        return {"min": [0, 0, 0], "max": [0, 0, 0], "size": [0, 0, 0], "centre": [0, 0, 0]}
    low = mesh.bounds[0]
    high = mesh.bounds[1]
    return {
        "min": [round(float(v), 5) for v in low],
        "max": [round(float(v), 5) for v in high],
        "size": [round(float(v), 5) for v in (high - low)],
        "centre": [round(float(v), 5) for v in (high + low) / 2.0],
    }
