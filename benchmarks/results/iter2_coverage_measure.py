"""Independent measurement of the 66-view watertight result (iter2_coverage) and its comparison
with the 20-view baseline (iter1c_tune). Reads artefacts only; never runs the pipeline.

    python benchmarks/results/iter2_coverage_measure.py
    OBJ3D_OUTPUT=/path/to/run/output python benchmarks/results/iter2_coverage_measure.py

Writes `_raw2.json` next to this file and prints the same JSON.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
# Artefacts are not committed. Point this at the run root with OBJ3D_OUTPUT when measuring a
# published run; the default is the local output/ directory next to the checkout.
OUT = Path(os.environ.get("OBJ3D_OUTPUT", REPO / "output"))
FINAL = OUT / "final"
RUN = OUT / "iter2_coverage"
RECON = RUN / "reconstructions" / "photogrammetry"
OLD_RUN = OUT / "iter1c_tune"
OLD_RECON = OLD_RUN / "reconstructions" / "photogrammetry"
PIPE = REPO
RES = Path(__file__).resolve().parent

#: viewer/demo files the developer dropped into final/; not pipeline artefacts, excluded from sizes
VIEWER_FILES = ("model-viewer.min.js", "start_viewer.bat", "viewer.html", "VIEWER.md")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(PIPE), *args], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def topology(mesh: trimesh.Trimesh, weld: bool = True) -> dict:
    """Watertight facts computed from the mesh itself: edges, boundary loops, euler, components."""
    m = mesh.copy()
    if weld:
        m.merge_vertices(merge_tex=True, merge_norm=True)
    faces = np.asarray(m.faces, dtype=np.int64)
    # Edge -> face incidence
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    edges_sorted = np.sort(edges, axis=1)
    uniq, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    boundary = uniq[counts == 1]
    nonmanifold = uniq[counts > 2]
    # Boundary loops: connected components of the boundary-edge graph over vertices
    loops = 0
    if len(boundary):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        n = len(m.vertices)
        g = coo_matrix((np.ones(len(boundary)), (boundary[:, 0], boundary[:, 1])), shape=(n, n))
        loops, _ = connected_components(g, directed=False)
        used = np.unique(boundary)
        loops = len({int(c) for c in _[used]}) if len(used) else 0
    labels = trimesh.graph.connected_component_labels(m.edges, node_count=len(m.vertices))
    face_labels = labels[faces[:, 0]]
    comps = len(np.unique(face_labels))
    euler = int(len(m.vertices) - len(uniq) + len(faces))
    return {
        "vertices_welded": int(len(m.vertices)),
        "faces": int(len(faces)),
        "edges_unique": int(len(uniq)),
        "boundary_edges": int(len(boundary)),
        "nonmanifold_edges": int(len(nonmanifold)),
        "boundary_loops": int(loops),
        "components": int(comps),
        "euler": euler,
        "watertight": bool(len(boundary) == 0 and len(nonmanifold) == 0),
        "winding_consistent": bool(m.is_winding_consistent),
    }


def uv_metrics(mesh: trimesh.Trimesh) -> dict:
    uv = getattr(mesh.visual, "uv", None)
    tex = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
    out = {"uv_array": None if uv is None else [int(uv.shape[0]), int(uv.shape[1])],
           "texture_px": None if tex is None else list(tex.size)}
    if uv is None or len(uv) != len(mesh.vertices):
        return out
    tri = uv[mesh.faces]
    area = 0.5 * np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
                        - (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1]))
    finite = np.isfinite(tri).all(axis=(1, 2))
    positive = area > 1e-12
    inside = ((tri >= -1e-6) & (tri <= 1 + 1e-6)).all(axis=(1, 2))
    out.update({
        "faces": int(len(tri)),
        "finite_uvs": int(finite.sum()),
        "positive_uv_area": int(positive.sum()),
        "inside_0_1": int(inside.sum()),
        "fraction_usable": round(float((finite & positive & inside).mean()), 6),
        "uv_area_total": round(float(area[positive].sum()), 6),
        "degenerate_faces": int(len(tri) - positive.sum()),
    })
    if out["texture_px"]:
        texels = out["texture_px"][0] * out["texture_px"][1]
        out["texels"] = int(texels)
        out["atlas_utilisation"] = round(out["uv_area_total"], 6)
        out["texels_per_face"] = round(texels * out["uv_area_total"] / len(tri), 3)
    return out


result: dict = {}

# ------------------------------------------------------------------ final artefacts (66 views)
meta = json.loads((FINAL / "metadata.json").read_text(encoding="utf-8"))
evaluation = json.loads((FINAL / "evaluation.json").read_text(encoding="utf-8"))
files = {}
for p in sorted(FINAL.iterdir()):
    if p.is_file() and p.name not in VIEWER_FILES:
        files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
viewer = {p.name: p.stat().st_size for p in FINAL.iterdir()
          if p.is_file() and p.name in VIEWER_FILES}
result["provenance"] = {
    "final_files": files,
    "final_total_bytes": sum(v["bytes"] for v in files.values()),
    "viewer_files_excluded_from_sizes": viewer,
    "viewer_total_bytes": sum(viewer.values()),
    "pipeline_recorded_source_sha256": meta["geometry"]["source_sha256"],
    "source_obj_sha256": sha256(RECON / "isolated_textured.obj"),
    "config_hash": meta["method"]["config_hash"],
    "declared_code_commit": meta["method"]["code_commit"],
    "pipeline_repo": {
        "path": PIPE.as_posix(),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "head": git("rev-parse", "--short", "HEAD"),
        "dirty_files_at_measurement": len([ln for ln in git("status", "--porcelain").splitlines()
                                           if ln.strip()]),
    },
    "created_at": meta["created_at"],
    "n_source_images": len(meta["source_images"]),
}
result["provenance"]["source_hash_match"] = (
    result["provenance"]["pipeline_recorded_source_sha256"]
    == result["provenance"]["source_obj_sha256"])

scene = trimesh.load(str(FINAL / "object.glb"), force="scene")
geom = list(scene.geometry.values())[0]
g = {
    "glb": {
        "meshes": len(scene.geometry),
        "vertices_glb": int(len(geom.vertices)),
        "faces": int(len(geom.faces)),
        "vertices_if_non_indexed": int(3 * len(geom.faces)),
        "bbox_min": [round(float(x), 6) for x in geom.bounds[0]],
        "bbox_max": [round(float(x), 6) for x in geom.bounds[1]],
        "extents": [round(float(x), 6) for x in geom.extents],
        "bbox_diagonal": round(float(np.linalg.norm(geom.extents)), 6),
        "area": round(float(geom.area), 6),
        "watertight_trimesh": bool(geom.is_watertight),
        "winding_consistent_trimesh": bool(geom.is_winding_consistent),
    },
    "topology_welded_glb": topology(geom),
    "uv": uv_metrics(geom),
    "metadata_claims": {
        "vertices_merged": meta["mesh"]["quality"]["vertices"],
        "faces": meta["mesh"]["quality"]["faces"],
        "watertight": meta["mesh"]["quality"]["watertight"],
        "boundary_edges": meta["mesh"]["quality"]["boundary_edges"],
        "nonmanifold_edges": meta["mesh"]["quality"]["nonmanifold_edges"],
        "components": meta["mesh"]["quality"]["components"],
        "euler": meta["mesh"]["quality"]["euler"],
    },
    "hole_fill": meta["mesh"]["hole_fill"],
    "texture_metadata": meta["texture"],
    "bounds": meta["bounds"],
    "up": meta["up"],
    "units": meta["units"],
}
result["geometry"] = g

# ------------------------------------------------------------------ 20-view baseline topology
old_iso = trimesh.load(str(OLD_RECON / "isolated_mesh.ply"), force="mesh")
result["baseline_20view"] = {
    "isolated_mesh_ply": topology(old_iso),
    "uv": uv_metrics(old_iso),
    "files_from_previous_measurement": json.loads(
        (RES / "iter1_p1_ignatius.json").read_text(encoding="utf-8"))["provenance"]["final_files"],
}

# ------------------------------------------------------------------ cameras
cam = json.loads((RUN / "cameras" / "report.json").read_text(encoding="utf-8"))
result["cameras"] = {
    "reported": {
        "n_input": cam["counts"]["n_input"],
        "n_registered": cam["counts"]["n_registered"],
        "registered_fraction": cam["counts"]["registered_fraction"],
        "points3d": cam["counts"]["points3d"],
        "mean_reproj_err_px": cam["reprojection"]["mean_reproj_err_px"],
        "median_of_image_means_px": cam["reprojection"]["median_of_image_means_px"],
        "p95_of_image_means_px": cam["reprojection"]["p95_of_image_means_px"],
        "mean_track_length": cam["structure"]["mean_track_length"],
        "mean_observations_per_image": cam["structure"]["mean_observations_per_image"],
        "components": cam["structure"]["components"],
        "timings_s": cam["timings_s"],
        "params": cam["params"],
        "fallback_used": cam["fallback_used"],
    },
    "derived": {
        "cameras_total_s": round(sum(cam["timings_s"].values()), 2),
        "matching_fraction_of_cameras": round(
            cam["timings_s"].get("matching_s", 0) / max(sum(cam["timings_s"].values()), 1), 4),
    },
}

# ------------------------------------------------------------------ isolation
rep = json.loads((RUN / "isolate" / "report.json").read_text(encoding="utf-8"))
result["isolation"] = {
    "faces": rep["faces"],
    "components": {"in": rep["components"]["in"], "out": rep["components"]["out"],
                   "dropped": [c for c in rep["components"]["table"] if not c["kept"]]},
    "mask_support": {"masks": rep["mask_support"]["mask_views"],
                     "votes_percentiles": rep["mask_support"]["votes_percentiles"]},
    "visibility": {"views": rep["visibility"]["views"],
                   "votes_percentiles": rep["visibility"]["votes_percentiles"],
                   "resolution": rep["visibility"]["resolution"]},
    "plane": rep["plane"],
    "hold_fill": rep["hole_fill"],
    "mesh_quality": rep["mesh_quality"],
    "unseen": rep["unseen"],
    "proxies": rep["proxies"],
    "bbox_before": rep["bbox_before"],
    "bbox_after": rep["bbox_after"],
    "warnings": rep["warnings"],
}

# ------------------------------------------------------------------ performance (all stages)
rows = []
for p in sorted(RUN.rglob("stats*.json")):
    s = json.loads(p.read_text(encoding="utf-8"))
    rows.append({"stage": s.get("stage"), "runtime_s": s.get("runtime_s"),
                 "peak_rss_mb": s.get("peak_rss_mb"), "peak_vram_mb": s.get("peak_vram_mb"),
                 "started_at": s.get("started_at"), "path": p.relative_to(RUN).as_posix()})
rows.sort(key=lambda r: (r["started_at"] or "", r["stage"] or ""))
perf = {
    "stages": rows,
    "sum_runtime_s": round(sum(r["runtime_s"] for r in rows if r["runtime_s"]), 3),
    "peak_rss_mb": max(r["peak_rss_mb"] for r in rows if r["peak_rss_mb"]),
    "peak_vram_mb": max(r["peak_vram_mb"] for r in rows if r["peak_vram_mb"]),
    "evaluation_json": {"stage_runtime_s": evaluation["performance"]["stage_runtime_s"],
                        "peak_rss_mb": evaluation["performance"]["peak_rss_mb"],
                        "peak_vram_mb": evaluation["performance"]["peak_vram_mb"],
                        "output_bytes": evaluation["performance"]["output_bytes"]},
    "note": "cameras ran for real this time (3,143.5 s); the 20-view baseline reused its model",
}
perf["vram_peak_delta_mb"] = round(perf["peak_vram_mb"] - 190.0, 1)
perf["reconstruct"] = json.loads((RECON / "stats.json").read_text(encoding="utf-8"))["counters"]
perf["recon_metadata"] = {
    "mesh": json.loads((RECON / "metadata.json").read_text(encoding="utf-8"))["mesh"],
    "dense": json.loads((RECON / "metadata.json").read_text(encoding="utf-8")).get("dense"),
    "texture": json.loads((RECON / "metadata.json").read_text(encoding="utf-8")).get("texture"),
}
result["performance"] = perf

result["rendering"] = {
    "status": "not measured",
    "reason": "no offscreen renderer in this environment (pyrender/pyglet/Blender absent)",
}

# ------------------------------------------------------------------ independent contamination PROXY
# Face-centroid projection into the 66 masks at the 66 camera poses (same method as the 20-view
# check): a face is contaminated if it projects outside the mask in >=50% of the views where it
# projects inside the image. No occlusion test. Filled faces are reported separately because they were
# never observed.
iso_mesh = trimesh.load(str(RECON / "isolated_mesh.ply"), force="mesh")
verts = np.asarray(iso_mesh.vertices, dtype=np.float64)
faces = np.asarray(iso_mesh.faces, dtype=np.int64)
centroids = verts[faces].mean(axis=1)
cams = json.loads((RUN / "cameras" / "camera_models.json").read_text(encoding="utf-8"))
mask_paths = {p.stem: p for p in (RUN / "masks").glob("*.png")}
views = sorted(cams["views"], key=lambda v: v["image_name"])
inside_image = np.zeros((len(centroids), len(views)), dtype=bool)
inside_mask = np.zeros((len(centroids), len(views)), dtype=bool)
for j, view in enumerate(views):
    K = np.asarray(view["K"], dtype=np.float64)
    R = np.asarray(view["R_wc"], dtype=np.float64)
    t = np.asarray(view["t_wc"], dtype=np.float64)
    cam = centroids @ R.T + t
    z = cam[:, 2]
    uvw = cam @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        u = uvw[:, 0] / uvw[:, 2]
        v = uvw[:, 1] / uvw[:, 2]
    h, w = view["height"], view["width"]
    ok = (z > 0) & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui = np.clip(np.rint(u).astype(np.int64, copy=False), 0, w - 1)
    vi = np.clip(np.rint(v).astype(np.int64, copy=False), 0, h - 1)
    mask = np.asarray(Image.open(mask_paths[Path(view["image_name"]).stem]).convert("L")) > 0
    inside_image[:, j] = ok
    inside_mask[:, j] = ok & mask[vi, ui]
n_views = inside_image.sum(axis=1)
eligible = n_views >= 2
outside_frac = (inside_image & ~inside_mask).sum(axis=1) / np.maximum(n_views, 1)
bad = eligible & (outside_frac >= 0.5)
result["isolation"]["independent_proxy"] = {
    "label": "PROXY",
    "method": "face-centroid projection into the 66 SAM masks; no occlusion test; in-sample "
              "(the same masks drove mask-vote isolation)",
    "faces": int(len(centroids)),
    "views": int(len(views)),
    "coverage_faces_ge2_views": round(float(eligible.mean()), 6),
    "faces_outside_mask_ge50pct": int(bad.sum()),
    "contamination_fraction_of_eligible": round(float(bad.sum() / max(eligible.sum(), 1)), 6),
    "mean_outside_fraction": round(float(outside_frac[eligible].mean()), 6),
    "per_view_inside_mask_fraction": {
        "min": round(float(min((inside_mask[:, j].sum() / max(inside_image[:, j].sum(), 1))
                               for j in range(len(views)))), 4),
        "max": round(float(max((inside_mask[:, j].sum() / max(inside_image[:, j].sum(), 1))
                               for j in range(len(views)))), 4),
        "mean": round(float(np.mean([inside_mask[:, j].sum() / max(inside_image[:, j].sum(), 1)
                                     for j in range(len(views))])), 4),
    },
    "pipeline_reported": rep["proxies"],
}

# Second variant: front-facing only (cheap occlusion stand-in; the pipeline uses a real z-buffer).
normals = np.asarray(iso_mesh.face_normals, dtype=np.float64)
front = np.zeros((len(centroids), len(views)), dtype=bool)
for j, view in enumerate(views):
    R = np.asarray(view["R_wc"], dtype=np.float64)
    t = np.asarray(view["t_wc"], dtype=np.float64)
    centre = -R.T @ t
    cam = centroids @ R.T + t
    ok = (cam[:, 2] > 0) & inside_image[:, j]
    front[:, j] = ok & (np.einsum("ij,ij->i", normals, centre[None, :] - centroids) > 0)
front_n = front.sum(axis=1)
front_ok = front_n >= 2
front_frac = (front & ~inside_mask).sum(axis=1) / np.maximum(front_n, 1)
result["isolation"]["independent_proxy"]["front_facing_only"] = {
    "faces_with_ge2_front_facing_views": int(front_ok.sum()),
    "contamination_fraction": round(float((front_ok & (front_frac >= 0.5)).sum()
                                          / max(front_ok.sum(), 1)), 6),
}

out = RES / "_raw2.json"
out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(result, indent=2))
