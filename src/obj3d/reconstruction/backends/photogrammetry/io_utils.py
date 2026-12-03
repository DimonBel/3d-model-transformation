"""Small PLY/IO helpers shared by the dense, mesh and texture stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from obj3d.reconstruction.base import ReconstructionError


@dataclass(frozen=True, slots=True)
class PlyElement:
    name: str
    count: int


def read_ply_header(path: Path) -> tuple[str, list[PlyElement], int]:
    """Return ``(format, elements, header_bytes)`` without reading the payload."""
    path = Path(path)
    if not path.is_file():
        raise ReconstructionError(f"PLY not found: {path}")
    with path.open("rb") as handle:
        header = bytearray()
        while True:
            line = handle.readline()
            if not line:
                raise ReconstructionError(f"PLY {path} has no end_header")
            header.extend(line)
            if line.strip() == b"end_header":
                break
            if len(header) > 1_000_000:
                raise ReconstructionError(f"PLY {path} header is absurdly large")
    text = header.decode("ascii", errors="replace").splitlines()
    fmt = ""
    elements: list[PlyElement] = []
    for line in text:
        line = line.strip()
        if line.startswith("format "):
            fmt = line.split()[1]
        elif line.startswith("element "):
            parts = line.split()
            if len(parts) >= 3:
                elements.append(PlyElement(parts[1], int(parts[2])))
    return fmt, elements, len(header)


def ply_counts(path: Path) -> tuple[int, int]:
    """(vertex count, face count) from the header; face count 0 for point clouds."""
    _, elements, _ = read_ply_header(path)
    counts = {element.name: element.count for element in elements}
    return int(counts.get("vertex", 0)), int(counts.get("face", 0))


def read_ply_vertices(path: Path, *, max_points: int | None = None) -> np.ndarray:
    """Read vertex positions with trimesh (binary or ASCII, point cloud or mesh)."""
    try:
        import trimesh
    except Exception as exc:  # pragma: no cover - trimesh is a hard dependency
        raise ReconstructionError(f"trimesh is required to read PLY vertices: {exc}") from exc
    loaded = trimesh.load(str(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if hasattr(g, "vertices")]
        if not meshes:
            return np.zeros((0, 3), dtype=np.float64)
        vertices = np.concatenate([np.asarray(m.vertices) for m in meshes], axis=0)
    else:
        vertices = np.asarray(getattr(loaded, "vertices", np.zeros((0, 3))))
    if max_points is not None and max_points > 0 and len(vertices) > max_points:
        step = max(1, len(vertices) // max_points)
        vertices = vertices[::step]
    return vertices.astype(np.float64, copy=False)


def write_ascii_mesh_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> Path:
    """Write a minimal triangle PLY (geometry only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ReconstructionError(f"vertices must be Nx3, got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ReconstructionError(f"faces must be Nx3, got {faces.shape}")
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(vertices)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write(f"element face {len(faces)}\n")
        handle.write("property list uchar int vertex_indices\n")
        handle.write("end_header\n")
        for x, y, z in vertices:
            handle.write(f"{x:.9g} {y:.9g} {z:.9g}\n")
        for a, b, c in faces:
            handle.write(f"3 {int(a)} {int(b)} {int(c)}\n")
    return path


def average_depth_range_from_ply(path: Path) -> tuple[float, float] | None:
    """Not used for scoring: a coarse bbox-derived sanity range for logging."""
    vertices = read_ply_vertices(path, max_points=5000)
    if vertices.size == 0:
        return None
    return float(np.linalg.norm(vertices, axis=1).min()), float(
        np.linalg.norm(vertices, axis=1).max()
    )
