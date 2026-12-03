"""Connected-component filtering by **mask support**, not by size (stage 9, task §4).

A large background component (a wall fragment, the base of a building) can easily out-size the
object; keeping "the biggest" would keep the wrong thing. Each component is scored by the mean mask
support of its faces and kept only when that support and its face count clear the thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import trimesh


@dataclass(slots=True)
class Component:
    index: int
    face_ids: np.ndarray
    n_faces: int
    support: float
    bbox: list[list[float]]
    centroid: list[float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "faces": int(self.n_faces),
            "support": round(float(self.support), 4),
            "bbox": [[round(float(v), 4) for v in row] for row in self.bbox],
            "centroid": [round(float(v), 4) for v in self.centroid],
        }


def face_components(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    """Face indices per connected component (via shared edges).

    COLMAP's ``mesh_texturer`` writes a non-indexed OBJ (three vertices per triangle) and trimesh's
    ``merge_vertices`` keeps most of them separate when UVs differ, so a raw ``face_adjacency`` sees
    thousands of isolated faces. Positions are welded explicitly (rounded to 1e-6) for the graph
    only: face order and the original mesh with its UVs are untouched.
    """
    if len(mesh.faces) == 0:  # pragma: no cover - defensive
        return []
    positions = np.round(np.asarray(mesh.vertices, dtype=np.float64), 6)
    unique, inverse = np.unique(positions, axis=0, return_inverse=True)
    welded_faces = inverse[np.asarray(mesh.faces, dtype=np.int64)].reshape(-1, 3)
    welded = trimesh.Trimesh(vertices=unique, faces=welded_faces, process=False)
    labels = trimesh.graph.connected_components(
        welded.face_adjacency, nodes=np.arange(len(welded.faces))
    )
    return [np.asarray(sorted(component), dtype=np.int64) for component in labels]


def describe_components(
    mesh: trimesh.Trimesh,
    components: list[np.ndarray],
    *,
    support_per_face: np.ndarray,
    max_support: float,
) -> list[Component]:
    """Build the component table with normalised support (1.0 = in every mask view)."""
    described: list[Component] = []
    for index, faces in enumerate(components):
        support = float(np.mean(support_per_face[faces])) / max(1e-9, max_support)
        bounds = mesh.vertices[np.unique(mesh.faces[faces])]
        bbox = np.stack([bounds.min(axis=0), bounds.max(axis=0)])
        described.append(
            Component(
                index=index,
                face_ids=faces,
                n_faces=int(len(faces)),
                support=round(support, 4),
                bbox=bbox.round(4).tolist(),
                centroid=bounds.mean(axis=0).round(4).tolist(),
            )
        )
    return described


def select_components(
    components: list[Component], *, min_faces: int, min_support: float
) -> tuple[list[Component], list[dict[str, Any]]]:
    """Keep components by support + size; return the kept ones and the table with verdicts."""
    kept: list[Component] = []
    table: list[dict[str, Any]] = []
    for component in components:
        reason = None
        if component.n_faces < min_faces:
            reason = f"faces {component.n_faces} < min_faces {min_faces}"
        elif component.support < min_support:
            reason = f"support {component.support:.3f} < min_support {min_support}"
        entry = component.as_dict()
        entry["kept"] = reason is None
        entry["reason"] = reason
        table.append(entry)
        if reason is None:
            kept.append(component)
    table.sort(key=lambda row: (-row["faces"], row["support"]))
    return kept, table
