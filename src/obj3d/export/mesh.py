"""Mesh loading and normalisation for export.

The export stage never invents geometry: it loads exactly the mesh it is given, validates it,
and reports what it found. Textures are passed through untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

from ..errors import StageError

SUPPORTED_SUFFIXES = {".ply", ".obj", ".glb", ".gltf", ".stl", ".off"}


@dataclass(slots=True)
class MeshData:
    mesh: trimesh.Trimesh
    texture: Image.Image | None
    source: Path
    vertices_in: int
    faces_in: int
    warnings: list[str]
    welded: dict[str, Any] | None = None

    @property
    def has_uv(self) -> bool:
        uv = getattr(self.mesh.visual, "uv", None)
        return uv is not None and len(uv) == len(self.mesh.vertices)


def material_image(material) -> "Image.Image | None":
    """Return the base-colour image from a trimesh material, across trimesh versions.

    trimesh <=4 kept it on ``material.image``; trimesh 5 PBR materials expose
    ``baseColorTexture`` instead. Both are handled here so callers do not care.
    """
    if material is None:
        return None
    for attribute in ("image", "baseColorTexture"):
        candidate = getattr(material, attribute, None)
        if candidate is None:
            continue
        if isinstance(candidate, Image.Image):
            return candidate
        if isinstance(candidate, np.ndarray):
            return Image.fromarray(candidate)
    return None


def _concatenate(scene: trimesh.Scene) -> trimesh.Trimesh:
    geometries = [g for g in scene.geometry.values() if isinstance(g, trimesh.Trimesh)]
    if not geometries:
        raise StageError("mesh file contains no triangle geometry")
    if len(geometries) == 1:
        return geometries[0].copy()
    concatenated = trimesh.util.concatenate(geometries)
    if not isinstance(concatenated, trimesh.Trimesh):  # pragma: no cover - defensive
        raise StageError("could not merge scene geometries into one mesh")
    return concatenated


def weld_vertices(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, dict[str, Any] | None]:
    """Merge vertices that are identical in position (+UV) and keep UV seams intact.

    Photogrammetry OBJ/PLY output is often non-indexed: every triangle owns three vertices, so a
    230k-face mesh carries 690k vertices. Emitting that verbatim makes OBJ/GLB huge and slow.
    Merging on (x, y, z) alone would destroy UV seams (shared positions with different atlas
    coordinates), so the key includes UV when the mesh is textured. Only exactly identical
    vertices are merged, so geometry and texture coordinates are preserved; vertex normals are
    recomputed by trimesh from the merged faces.
    """
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return mesh, None
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    uv = getattr(mesh.visual, "uv", None)
    kind = getattr(mesh.visual, "kind", None)
    has_uv = uv is not None and len(uv) == len(vertices) and kind != "vertex"
    if kind not in (None, "texture"):
        # Vertex colours are carried per vertex; merging them safely is out of scope here.
        return mesh, None
    if has_uv:
        key = np.concatenate([vertices, np.asarray(uv, dtype=np.float64)], axis=1)
        key_name = "position+uv"
    else:
        key = vertices
        key_name = "position"
    unique, inverse = np.unique(key, axis=0, return_inverse=True)
    if len(unique) == len(vertices):
        return mesh, None
    faces = np.asarray(mesh.faces, dtype=np.int64)
    new_faces = inverse[faces]
    keep = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    dropped = int((~keep).sum())
    new_faces = new_faces[keep]
    welded = trimesh.Trimesh(vertices=unique[:, :3], faces=new_faces, process=False)
    if has_uv:
        welded.visual = trimesh.visual.TextureVisuals(
            uv=unique[:, 3:5], material=getattr(mesh.visual, "material", None)
        )
    info = {
        "key": key_name,
        "vertices_before": int(len(vertices)),
        "vertices_after": int(len(unique)),
        "faces_before": int(len(faces)),
        "faces_after": int(len(new_faces)),
        "degenerate_faces_removed": dropped,
        "note": "exact position(+UV) weld; UV seams preserved",
    }
    return welded, info


def load_mesh(path: Path | str) -> MeshData:
    path = Path(path)
    if not path.is_file():
        raise StageError(f"mesh file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise StageError(
            f"unsupported mesh format '{path.suffix}' (supported: {', '.join(sorted(SUPPORTED_SUFFIXES))})"
        )
    try:
        obj = trimesh.load(str(path), force="mesh", process=False)
    except Exception as exc:
        raise StageError(f"could not load mesh {path.name}: {type(exc).__name__}: {exc}") from exc

    mesh = _concatenate(obj) if isinstance(obj, trimesh.Scene) else obj
    if not isinstance(mesh, trimesh.Trimesh):  # pragma: no cover - defensive
        raise StageError(f"{path.name} did not produce a triangle mesh")

    warnings: list[str] = []
    vertices_in, faces_in = int(len(mesh.vertices)), int(len(mesh.faces))
    if faces_in == 0:
        raise StageError(f"{path.name} contains no faces (point clouds cannot be exported yet)")
    if mesh.is_empty:
        raise StageError(f"{path.name} is empty")

    texture: Image.Image | None = None
    visual = mesh.visual
    if getattr(visual, "kind", None) == "texture":
        texture = material_image(getattr(visual, "material", None))
        if texture is None:
            warnings.append("texture visual has no image; exporting untextured")
        elif max(texture.size) <= 2:
            # PLY (and some GLB) round-trips keep texcoords but bake the image away; trimesh then
            # hands back a 1x1/2x2 placeholder. Shipping that as a "texture" would be misleading.
            warnings.append(
                f"texture image is a placeholder ({texture.size[0]}x{texture.size[1]}); "
                "treating the mesh as untextured (use OBJ+MTL+PNG or GLB to keep the atlas)"
            )
            texture = None
    elif getattr(visual, "kind", None) == "vertex":
        warnings.append("mesh has vertex colours only (no UV texture)")

    if texture is not None and not MeshData(mesh, texture, path, vertices_in, faces_in, []).has_uv:
        warnings.append("texture present but UVs missing/invalid; texture will be dropped")
        texture = None

    if texture is None and getattr(visual, "kind", None) == "texture":
        # Drop the (now unused) UV+material visual: trimesh's GLB writer would otherwise invent a
        # 2x2 white texture for the UV set, and the GLB would carry a texture the metadata says
        # does not exist.
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh)

    nonfinite = ~np.isfinite(np.asarray(mesh.vertices, dtype=np.float64)).all(axis=1)
    if bool(nonfinite.any()):
        raise StageError(f"{path.name} has {int(nonfinite.sum())} non-finite vertices")

    mesh, weld_info = weld_vertices(mesh)

    return MeshData(
        mesh=mesh,
        texture=texture,
        source=path,
        vertices_in=vertices_in,
        faces_in=faces_in,
        warnings=warnings,
        welded=weld_info,
    )


def centre_at_origin(mesh: trimesh.Trimesh) -> np.ndarray:
    """Translate so the bounding-box centre is the origin. Returns the applied offset."""
    centre = np.asarray(mesh.bounding_box.centroid, dtype=np.float64)
    mesh.apply_translation(-centre)
    return centre


def rotate_up_to_y(mesh: trimesh.Trimesh, world_up: np.ndarray) -> np.ndarray:
    """Rotate so ``world_up`` maps onto +Y. Returns the 4x4 rotation used."""
    up = np.asarray(world_up, dtype=np.float64)
    norm = np.linalg.norm(up)
    if norm < 1e-12:  # pragma: no cover - guarded by the estimator
        return np.eye(4)
    up = up / norm
    target = np.array([0.0, 1.0, 0.0])
    if float(np.dot(up, target)) > 1.0 - 1e-9:
        return np.eye(4)
    if float(np.dot(up, target)) < -1.0 + 1e-9:
        # 180 deg about X (or any axis perpendicular to up)
        axis = np.array([1.0, 0.0, 0.0])
        matrix = trimesh.transformations.rotation_matrix(np.pi, axis)
    else:
        axis = np.cross(up, target)
        angle = float(np.arccos(np.clip(np.dot(up, target), -1.0, 1.0)))
        matrix = trimesh.transformations.rotation_matrix(angle, axis / np.linalg.norm(axis))
    mesh.apply_transform(matrix)
    return np.asarray(matrix)
