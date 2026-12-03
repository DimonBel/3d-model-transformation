"""Boundary detection and **inferred** hole filling (stage 9, iteration 2a).

Poisson/Delaunay meshes of a real capture are usually open: a boundary loop is a surface the
cameras never saw (or the mesher trimmed away). Filling it invents geometry — the patch is
*inferred*, not measured. This module therefore:

* reports the boundary structure precisely (loops, boundary edges, non-manifold edges);
* fills only closed boundary loops, with an explicit centroid fan, and labels every filled face;
* keeps the observed faces and their UVs untouched, and gives each new centroid the mean UV of the
  loop so the atlas stays valid (the filled patch samples the rim colour, which is honest enough
  for an inferred surface).

COLMAP's textured OBJ is non-indexed (three vertices per triangle), so connectivity and watertight
tests run on a position-welded copy; the fill is applied to the textured mesh through a welded-edge
map, so chart seams and per-corner UVs survive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import trimesh

from .components import face_components


def _material_image(material: Any) -> Any:
    """The PIL atlas from a trimesh material, without importing the export package (cycle)."""
    image = getattr(material, "image", None)
    if image is None:
        image = getattr(getattr(material, "baseColorTexture", None), "image", None)
    return image


def _directed_edges(faces: np.ndarray) -> np.ndarray:
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    return np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)


def _unique_edges(directed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keys = np.sort(directed, axis=1)
    unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return unique, counts[np.asarray(inverse).reshape(-1)]


def boundary_directed_edges(faces: np.ndarray) -> np.ndarray:
    """Directed face edges that occur exactly once (the rim of an open surface)."""
    directed = _directed_edges(faces)
    _, occurrences = _unique_edges(directed)
    return directed[occurrences == 1]


def loops_from_edges(directed: np.ndarray) -> tuple[list[list[int]], int]:
    """Closed vertex loops and the number of chains that did not close (non-manifold rims)."""
    outgoing: dict[int, list[int]] = {}
    for a, b in directed:
        outgoing.setdefault(int(a), []).append(int(b))
        outgoing[int(a)].sort()
    unused = {(int(a), int(b)) for a, b in directed}
    loops: list[list[int]] = []
    unclosed = 0
    for start_a, start_b in sorted(unused):
        if (start_a, start_b) not in unused:
            continue
        vertices = [start_a]
        a, b = start_a, start_b
        closed = False
        while True:
            if (a, b) not in unused:
                break
            unused.discard((a, b))
            vertices.append(b)
            if b == start_a:
                closed = True
                break
            candidates = [v for v in outgoing.get(b, []) if (b, v) in unused]
            if not candidates:  # dead end: the rim is not a simple cycle
                break
            a, b = b, candidates[0]
        if closed and len(vertices) - 1 >= 3:
            loops.append(vertices[:-1])
        else:
            unclosed += 1
    return loops, unclosed


def split_simple_cycles(loop: list[int]) -> list[list[int]]:
    """Split a closed rim walk at repeated vertices (figure-eight rims) into simple cycles.

    A fan over a self-touching loop creates duplicate edges (non-manifold). Splitting at the
    shared vertex gives several simple cycles; each closes independently and they meet only at a
    vertex, not along an edge.
    """
    cycles: list[list[int]] = []
    stack: list[int] = []
    position: dict[int, int] = {}
    for vertex in loop:
        if vertex in position:
            start = position[vertex]
            cycle = stack[start:]
            if len(cycle) >= 3:
                cycles.append(cycle)
            for member in cycle:
                position.pop(member, None)
            del stack[start:]
        stack.append(vertex)
        position[vertex] = len(stack) - 1
    if len(stack) >= 3:  # pragma: no cover - a closing walk should not leave a chain
        cycles.append(stack)
    return cycles


def weld(mesh: trimesh.Trimesh, digits: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position-welded ``(vertices, faces, inverse)`` for connectivity tests (UVs ignored)."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    rounded = np.round(vertices, digits)
    unique, inverse = np.unique(rounded, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    faces = inverse[np.asarray(mesh.faces, dtype=np.int64)].reshape(-1, 3)
    return unique, faces, inverse


def mesh_quality(mesh: trimesh.Trimesh) -> dict[str, Any]:
    """Watertightness and boundary structure, measured on the welded topology."""
    vertices, faces, _ = weld(mesh)
    unique_edges, occurrences = _unique_edges(_directed_edges(faces))
    boundary = int((occurrences == 1).sum())
    nonmanifold = int((occurrences > 2).sum())
    welded = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "watertight": bool(welded.is_watertight),
        "winding_consistent": bool(welded.is_winding_consistent),
        "boundary_edges": boundary,
        "nonmanifold_edges": nonmanifold,
        "components": int(len(face_components(welded))),
        "euler": int(len(vertices) - len(unique_edges) + len(faces)),
    }


@dataclass(slots=True)
class HoleFillResult:
    mesh: trimesh.Trimesh
    info: dict[str, Any] = field(default_factory=dict)


def fill_boundary_loops(
    mesh: trimesh.Trimesh,
    *,
    max_hole_edges: int = 5000,
    max_holes: int = 64,
) -> HoleFillResult:
    """Close simple boundary loops with a centroid fan; label the result as inferred."""
    before = mesh_quality(mesh)
    welded_vertices, welded_faces, inverse = weld(mesh)
    directed = boundary_directed_edges(welded_faces)
    loop_walks, unclosed = loops_from_edges(directed)
    loops = [cycle for walk in loop_walks for cycle in split_simple_cycles(walk)]

    # map each welded boundary directed edge to the one textured edge that carries it
    textured_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    textured_directed = _directed_edges(faces)
    welded_directed = inverse[textured_directed]
    boundary_pairs = {(int(a), int(b)) for a, b in directed}
    textured_edge: dict[tuple[int, int], tuple[int, int]] = {}
    for (i, j), (a, b) in zip(textured_directed, welded_directed, strict=True):
        key = (int(a), int(b))
        if key in boundary_pairs:
            textured_edge.setdefault(key, (int(i), int(j)))

    uv = getattr(mesh.visual, "uv", None)
    uv = np.asarray(uv, dtype=np.float64) if uv is not None else None
    if uv is not None and len(uv) != len(textured_vertices):
        uv = None

    order = sorted(range(len(loops)), key=lambda k: (len(loops[k]), min(loops[k])))
    skipped: list[dict[str, Any]] = []
    selected: list[list[int]] = []
    for index in order:
        loop = loops[index]
        if len(loop) > int(max_hole_edges):
            skipped.append({"vertices": len(loop), "reason": f"loop > max_hole_edges {max_hole_edges}"})
            continue
        if len(selected) >= int(max_holes):
            skipped.append({"vertices": len(loop), "reason": f"more than max_holes {max_holes}"})
            continue
        selected.append(loop)

    new_faces: list[tuple[int, int, int]] = []
    centroids: list[np.ndarray] = []
    centroid_uvs: list[np.ndarray] = []
    filled_loops = 0
    for loop in selected:
        pairs = []
        corner_uvs = []
        for k, a in enumerate(loop):
            b = loop[(k + 1) % len(loop)]
            pair = textured_edge.get((int(a), int(b)))
            if pair is None:  # pragma: no cover - welding/mapping disagreement
                pairs = []
                break
            pairs.append(pair)
            if uv is not None:
                corner_uvs.extend([uv[pair[0]], uv[pair[1]]])
        if not pairs:
            skipped.append({"vertices": len(loop), "reason": "no textured edge mapping"})
            continue
        centroid = welded_vertices[loop].mean(axis=0)
        c = len(textured_vertices) + len(centroids)
        centroids.append(centroid)
        if uv is not None:
            centroid_uvs.append(np.mean(np.asarray(corner_uvs), axis=0))
        for i, j in pairs:
            new_faces.append((j, i, c))  # reverse the rim direction -> consistent winding
        filled_loops += 1

    if not new_faces:
        info = {
            "enabled": True,
            "applied": False,
            "inferred": True,
            "method": "boundary_loop_fan",
            "loops_found": int(len(loops)),
            "loops_filled": 0,
            "rim_walks": int(len(loop_walks)),
            "unclosed_chains": int(unclosed),
            "skipped": skipped,
            "holes_before": int(len(loops)),
            "holes_after": int(len(loops)),
            "boundary_edges_before": before["boundary_edges"],
            "boundary_edges_after": before["boundary_edges"],
            "faces_added": 0,
            "vertices_added": 0,
        }
        return HoleFillResult(mesh=mesh, info=info)

    vertices = np.vstack([textured_vertices, np.asarray(centroids, dtype=np.float64)])
    all_faces = np.vstack([faces, np.asarray(new_faces, dtype=np.int64)])
    visual = None
    if uv is not None:
        all_uv = np.vstack([uv, np.asarray(centroid_uvs, dtype=np.float64)])
        visual = trimesh.visual.TextureVisuals(
            uv=all_uv, image=_material_image(getattr(mesh.visual, "material", None))
        )
    filled = trimesh.Trimesh(vertices=vertices, faces=all_faces, visual=visual, process=False)
    after = mesh_quality(filled)
    _, welded_after, _ = weld(filled)
    loops_after, unclosed_after = loops_from_edges(boundary_directed_edges(welded_after))
    info = {
        "enabled": True,
        "applied": True,
        "inferred": True,
        "method": "boundary_loop_fan",
        "definition": "one centroid vertex per loop, fan triangles; the patch was never observed",
        "loops_found": int(len(loops)),
        "loops_filled": int(filled_loops),
        "rim_walks": int(len(loop_walks)),
        "unclosed_chains": int(unclosed),
        "skipped": skipped,
        "holes_before": int(len(loops)),
        "holes_after": int(len(loops_after)),
        "unclosed_chains_after": int(unclosed_after),
        "boundary_edges_before": before["boundary_edges"],
        "boundary_edges_after": after["boundary_edges"],
        "faces_added": int(len(new_faces)),
        "vertices_added": int(len(centroids)),
        "filled_fraction_of_output": round(len(new_faces) / max(1, len(faces) + len(new_faces)), 5),
        "filled_bbox": None
        if not centroids
        else {
            "min": [round(float(v), 4) for v in np.min(centroids, axis=0)],
            "max": [round(float(v), 4) for v in np.max(centroids, axis=0)],
        },
        "watertight_before": before["watertight"],
        "watertight_after": after["watertight"],
    }
    return HoleFillResult(mesh=filled, info=info)
