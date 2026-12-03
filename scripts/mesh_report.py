"""Measure a mesh honestly: topology on welded positions, components, extent, texture.

Usage:
    python scripts/mesh_report.py path/to/mesh.ply [path/to/mesh.obj] --json

The textured OBJ produced by COLMAP is non-indexed, so trimesh's own ``is_watertight`` is
meaningless on it; this measures the position-welded topology instead and says so in ``method``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from obj3d.export.mesh import material_image
from obj3d.isolate.holes import mesh_quality


def measure(path: Path) -> dict:
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise SystemExit(f"{path} did not load as a single mesh")
    quality = mesh_quality(mesh)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    texture = material_image(getattr(mesh.visual, "material", None))
    uv = getattr(mesh.visual, "uv", None)
    return {
        "path": str(path),
        "format": path.suffix.lower(),
        "method": "welded_topology",
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "welded_vertices": quality["vertices"],
        "components": quality["components"],
        "watertight": quality["watertight"],
        "winding_consistent": quality["winding_consistent"],
        "boundary_edges": quality["boundary_edges"],
        "nonmanifold_edges": quality["nonmanifold_edges"],
        "euler": quality["euler"],
        "extent": [round(float(v), 5) for v in (bounds[1] - bounds[0])],
        "has_uv": uv is not None and len(uv) == len(mesh.vertices),
        "texture": None
        if texture is None
        else {
            "size": list(texture.size),
            "pixels": int(texture.size[0]) * int(texture.size[1]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("meshes", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="one JSON object per mesh")
    args = parser.parse_args()
    for path in args.meshes:
        report = measure(path)
        if args.json:
            print(json.dumps(report))
        else:
            print(
                f"{path}: {report['faces']} faces, {report['components']} components, "
                f"watertight={report['watertight']}, boundary_edges={report['boundary_edges']}, "
                f"extent={report['extent']}, texture={report['texture']}"
            )


if __name__ == "__main__":
    main()
