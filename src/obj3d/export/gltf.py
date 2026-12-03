"""Writers for the three output formats, with exact, portable filenames.

GLB and PLY go through trimesh. The OBJ triplet is written by hand because the output names
(``object.obj`` / ``object.mtl`` / ``object_texture_0.png``) and the MTL references are part of
the deliverable contract, and hand-writing keeps them stable across trimesh versions.
"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from ..errors import StageError
from ..io.atomic import atomic_write_bytes, ensure_dir

MTL_NAME = "object.mtl"
OBJ_NAME = "object.obj"
GLB_NAME = "object.glb"
PLY_NAME = "object.ply"
CLOSED_PLY_NAME = "object_closed.ply"
TEXTURE_NAME = "object_texture_0.png"


def write_glb(mesh: trimesh.Trimesh, path: Path) -> Path:
    try:
        payload = mesh.export(file_type="glb")
    except Exception as exc:  # pragma: no cover - exporter failure is fatal and reported
        raise StageError(f"GLB export failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, (bytes, bytearray)) or len(payload) == 0:  # pragma: no cover
        raise StageError("GLB export produced no data")
    return atomic_write_bytes(Path(path), bytes(payload))


def write_ply(mesh: trimesh.Trimesh, path: Path) -> Path:
    payload = mesh.export(file_type="ply")
    if not isinstance(payload, (bytes, bytearray)) or len(payload) == 0:  # pragma: no cover
        raise StageError("PLY export produced no data")
    return atomic_write_bytes(Path(path), bytes(payload))


def write_obj(
    mesh: trimesh.Trimesh,
    texture: Image.Image | None,
    out_dir: Path,
    *,
    scale: float = 1.0,
) -> dict[str, Path]:
    """Write ``object.obj`` (+ ``object.mtl`` + ``object_texture_0.png`` when textured)."""
    out_dir = ensure_dir(Path(out_dir))
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * float(scale)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    uv = None
    if texture is not None:
        uv = getattr(mesh.visual, "uv", None)
        uv = np.asarray(uv, dtype=np.float64) if uv is not None else None
        if uv is None or len(uv) != len(vertices):
            texture = None
            uv = None

    written: dict[str, Path] = {}
    target = out_dir / OBJ_NAME
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    chunk = 32768
    try:
        with tmp.open("w", encoding="ascii", newline="\n") as handle:
            handle.write("# obj3d export\n")
            handle.write(f"mtllib {MTL_NAME}\n" if texture else "# untextured\n")
            handle.write("o object\n")
            # Stream in chunks: a non-indexed 230k-face mesh is ~700k vertices, and materialising
            # every line (plus one joined string and one bytes copy) cost 9.6 GB RSS.
            for start in range(0, len(vertices), chunk):
                block = vertices[start : start + chunk]
                handle.write("".join(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in block))
            if uv is not None:
                # trimesh stores UVs with a top-left origin; OBJ expects bottom-left.
                for start in range(0, len(uv), chunk):
                    block = uv[start : start + chunk]
                    handle.write("".join(f"vt {t[0]:.6f} {1.0 - t[1]:.6f}\n" for t in block))
            for start in range(0, len(normals), chunk):
                block = normals[start : start + chunk]
                handle.write("".join(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n" for n in block))
            if texture:
                handle.write("usemtl material_0\n")
            for start in range(0, len(faces), chunk):
                block = faces[start : start + chunk]
                if uv is not None:
                    handle.write(
                        "".join(
                            "f %d/%d/%d %d/%d/%d %d/%d/%d\n"
                            % (a + 1, a + 1, a + 1, b + 1, b + 1, b + 1, c + 1, c + 1, c + 1)
                            for a, b, c in block
                        )
                    )
                else:
                    handle.write(
                        "".join(
                            "f %d//%d %d//%d %d//%d\n"
                            % (a + 1, a + 1, b + 1, b + 1, c + 1, c + 1)
                            for a, b, c in block
                        )
                    )
        os.replace(tmp, target)
    finally:
        if tmp.exists():  # pragma: no cover - only on failure
            tmp.unlink()
    written["obj"] = target
    if texture is not None:
        mtl = "\n".join(
            [
                "# obj3d export",
                "newmtl material_0",
                "Ka 1.000 1.000 1.000",
                "Kd 1.000 1.000 1.000",
                "Ks 0.000 0.000 0.000",
                "d 1.0",
                "illum 1",
                f"map_Kd {TEXTURE_NAME}",
                "",
            ]
        )
        written["mtl"] = atomic_write_bytes(out_dir / MTL_NAME, mtl.encode("ascii"))
        stream = BytesIO()
        texture.convert("RGB").save(stream, format="PNG")
        written["texture"] = atomic_write_bytes(out_dir / TEXTURE_NAME, stream.getvalue())
    return written


def verify_glb(path: Path) -> dict[str, object]:
    """Reload a GLB and report what a viewer would get. Raises on anything contract-violating."""
    try:
        loaded = trimesh.load(str(path), force="scene")
    except Exception as exc:
        raise StageError(f"written GLB does not load: {type(exc).__name__}: {exc}") from exc
    if not isinstance(loaded, trimesh.Scene):  # pragma: no cover - glb always loads as a scene
        raise StageError("GLB did not load as a scene")
    geometries = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
    if len(geometries) != 1:
        raise StageError(f"GLB contains {len(geometries)} meshes; the contract requires exactly 1")
    mesh = geometries[0]
    if len(mesh.faces) == 0:
        raise StageError("GLB mesh has no faces")
    visual = mesh.visual
    has_uv = getattr(visual, "uv", None) is not None and len(visual.uv) == len(mesh.vertices)
    from .mesh import material_image

    texture = material_image(getattr(visual, "material", None)) is not None
    return {
        "meshes": len(geometries),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "has_uv": bool(has_uv),
        "has_texture": bool(texture),
        "bytes": int(Path(path).stat().st_size),
        "bounds": np.asarray(mesh.bounds).round(6).tolist(),
    }
