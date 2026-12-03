"""Independent measurement of the iteration-1 P1 baseline (Ignatius).

Reads only the artefacts on disk; does not run or import the pipeline. Uses trimesh/numpy/PIL from an
unrelated venv. Run:

    D:\\UNI\\THESIS\\pr29-test\\.venv\\Scripts\\python.exe benchmarks/results/iter1_p1_ignatius_measure.py

Outputs JSON to stdout (captured into iter1_p1_ignatius.json by the operator) plus the derived checks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "output"
FINAL = OUT / "final"
RUN = OUT / "iter1c_tune"
RECON = RUN / "reconstructions" / "photogrammetry"

result: dict = {"provenance": {}, "geometry": {}, "isolation": {}, "cameras": {}, "performance": {},
                "checks": {}}


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- provenance
files = ["object.glb", "object.obj", "object.mtl", "object.ply", "object_texture_0.png",
         "metadata.json", "evaluation.json", "stats.json"]
result["provenance"]["final_files"] = {}
for name in files:
    p = FINAL / name
    if p.is_file():
        result["provenance"]["final_files"][name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}

meta = json.loads((FINAL / "metadata.json").read_text(encoding="utf-8"))
iso_report = json.loads((RUN / "isolate" / "report.json").read_text(encoding="utf-8"))
cam_report = json.loads((RUN / "cameras" / "report.json").read_text(encoding="utf-8"))
cams = json.loads((RUN / "cameras" / "camera_models.json").read_text(encoding="utf-8"))
viewset = json.loads((RUN / "datasets" / "viewset.json").read_text(encoding="utf-8"))
masks_meta = json.loads((RUN / "masks" / "masks.json").read_text(encoding="utf-8"))

source_obj = RECON / "isolated_textured.obj"
result["provenance"]["pipeline_recorded_source_sha256"] = meta["geometry"]["source_sha256"]
result["provenance"]["source_obj_sha256"] = sha256(source_obj)
result["provenance"]["source_hash_match"] = (
    result["provenance"]["pipeline_recorded_source_sha256"]
    == result["provenance"]["source_obj_sha256"])
result["provenance"]["pipeline"] = meta["method"]
result["provenance"]["config_hash"] = meta["method"]["config_hash"]
result["provenance"]["run_config_hash"] = viewset["config_hash"]
result["provenance"]["versions"] = meta["versions"]
result["provenance"]["dataset"] = {
    "id": "ignatius",
    "images": meta["source_images"][0]["name"] + f" .. {meta['source_images'][-1]['name']}",
    "n_views": len(meta["source_images"]),
    "image_dir": cam_report["data_root"],
}

# --------------------------------------------------------------------------- geometry (GLB)
scene = trimesh.load(str(FINAL / "object.glb"), force="scene")
geoms = list(scene.geometry.values())
geom = geoms[0]
uv = getattr(geom.visual, "uv", None)
mat = getattr(geom.visual, "material", None)
tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
g = result["geometry"]
g["glb"] = {
    "meshes": len(geoms),
    "vertices": int(len(geom.vertices)),
    "faces": int(len(geom.faces)),
    "vertices_is_3x_faces": bool(len(geom.vertices) == 3 * len(geom.faces)),
    "uv": None if uv is None else [int(uv.shape[0]), int(uv.shape[1])],
    "texture_px": None if tex is None else list(tex.size),
    "is_watertight": bool(geom.is_watertight),
    "winding_consistent": bool(geom.is_winding_consistent),
    "bbox_min": [round(float(x), 6) for x in geom.bounds[0]],
    "bbox_max": [round(float(x), 6) for x in geom.bounds[1]],
    "extents": [round(float(x), 6) for x in geom.extents],
    "bbox_diagonal": round(float(np.linalg.norm(geom.extents)), 6),
    "area": round(float(geom.area), 6),
    "volume_convex": None,
}
try:
    g["glb"]["volume_convex"] = round(float(geom.convex_hull.volume), 6)
except Exception as exc:  # noqa: BLE001
    g["glb"]["volume_convex"] = f"failed: {exc}"

# UV completeness: faces whose three UVs exist and whose UV area is non-degenerate.
if uv is not None and len(uv) == len(geom.vertices):
    tri = geom.faces
    uv_tri = uv[tri]  # (F, 3, 2)
    area_uv = 0.5 * np.abs(
        (uv_tri[:, 1, 0] - uv_tri[:, 0, 0]) * (uv_tri[:, 2, 1] - uv_tri[:, 0, 1])
        - (uv_tri[:, 2, 0] - uv_tri[:, 0, 0]) * (uv_tri[:, 1, 1] - uv_tri[:, 0, 1]))
    finite = np.isfinite(uv_tri).all(axis=(1, 2))
    positive = area_uv > 1e-12
    in01 = ((uv_tri >= -1e-6) & (uv_tri <= 1 + 1e-6)).all(axis=(1, 2))
    g["uv_faces"] = {
        "faces": int(len(tri)),
        "finite_uvs": int(finite.sum()),
        "positive_uv_area": int(positive.sum()),
        "inside_0_1": int(in01.sum()),
        "fraction_usable": round(float((finite & positive & in01).mean()), 6),
        "uv_area_total": round(float(area_uv[positive].sum()), 6),
        "uv_area_min": round(float(area_uv[positive].min()), 12) if positive.any() else None,
    }

# Components after welding: merge vertices that coincide within 1e-6 of the bbox diagonal.
iso = trimesh.load(str(RECON / "isolated_mesh.ply"), force="mesh")
g["isolated_mesh_ply"] = {
    "vertices": int(len(iso.vertices)), "faces": int(len(iso.faces)),
    "extents": [round(float(x), 6) for x in iso.extents],
    "is_watertight": bool(iso.is_watertight),
}
welded = iso.copy()
welded.merge_vertices(merge_tex=True, merge_norm=True)
labels = trimesh.graph.connected_component_labels(welded.edges, node_count=len(welded.vertices))
unique, counts = np.unique(labels, return_counts=True)
face_labels = labels[welded.faces[:, 0]]
fcounts = np.bincount(face_labels)
fcounts = fcounts[fcounts > 0]
areas = welded.area_faces
faces_per_label = np.bincount(face_labels, minlength=len(unique))
area_per_label = np.bincount(face_labels, weights=areas, minlength=len(unique))
area_per_label = area_per_label[area_per_label > 0]
g["components_after_welding"] = {
    "vertices_before": int(len(iso.vertices)),
    "vertices_after_merge": int(len(welded.vertices)),
    "count": int(len(fcounts)),
    "count_ge_0p1pct_area": int((area_per_label / welded.area >= 0.001).sum()),
    "largest_area_fraction": round(float(area_per_label.max() / welded.area), 6),
    "faces_per_component_top5": sorted([int(x) for x in fcounts], reverse=True)[:5],
}

# GLB components after welding too (it is the delivered artefact).
glb_w = geom.copy()
glb_w.merge_vertices(merge_tex=True, merge_norm=True)
glb_labels = trimesh.graph.connected_component_labels(glb_w.edges, node_count=len(glb_w.vertices))
glb_counts = np.bincount(glb_labels[glb_w.faces[:, 0]])
glb_counts = glb_counts[glb_counts > 0]
g["glb_components_after_welding"] = {
    "vertices_after_merge": int(len(glb_w.vertices)),
    "count": int(len(glb_counts)),
    "largest_face_fraction": round(float(glb_counts.max() / len(glb_w.faces)), 6),
}

# --------------------------------------------------------------------------- cameras
c = result["cameras"]
c["reported"] = {
    "n_input": cam_report["counts"]["n_input"],
    "n_registered": cam_report["counts"]["n_registered"],
    "registered_fraction": cam_report["counts"]["registered_fraction"],
    "points3d": cam_report["counts"]["points3d"],
    "mean_reproj_err_px": cam_report["reprojection"]["mean_reproj_err_px"],
    "median_of_image_means_px": cam_report["reprojection"]["median_of_image_means_px"],
    "p95_of_image_means_px": cam_report["reprojection"]["p95_of_image_means_px"],
    "mean_track_length": cam_report["structure"]["mean_track_length"],
    "mean_observations_per_image": cam_report["structure"]["mean_observations_per_image"],
    "components": cam_report["structure"]["components"],
    "camera_model": cam_report["params"]["camera_model"],
    "matcher": cam_report["params"]["matcher"],
    "max_image_size": cam_report["params"]["max_image_size"],
    "reused_existing_model": cam_report["applied_colmap_options"]["reused_existing_model"],
    "runtime_s": cam_report["timings_s"]["reused_s"],
    "source": cam_report["source"],
}
per_view = [v["mean_reproj_err_px"] for v in cams["views"] if v.get("mean_reproj_err_px") is not None]
c["derived"] = {
    "n_views_in_model": len(cams["views"]),
    "n_active_flag_true": sum(1 for v in cams["views"] if v.get("active")),
    "reproj_min": round(float(np.min(per_view)), 4),
    "reproj_max": round(float(np.max(per_view)), 4),
    "reproj_median": round(float(np.median(per_view)), 4),
    "extrinsic_convention": cams["extrinsic_convention"],
    "intrinsics_space": cams["intrinsics_space"],
    "nonzero_distortion": sum(1 for v in cams["views"] if any(abs(x) > 0 for x in v["distortion"])),
    "fx": round(float(cams["views"][0]["K"][0][0]), 3),
    "fy": round(float(cams["views"][0]["K"][1][1]), 3),
    "cx": float(cams["views"][0]["K"][0][2]),
    "cy": float(cams["views"][0]["K"][1][2]),
}
c["inconsistency"] = {
    "camera_models_active_true": c["derived"]["n_active_flag_true"],
    "viewset_active": viewset["counts"]["active"],
    "note": "camera_models.views[].active disagrees with viewset.json; the run used 20 views "
            "(reconstruct stats views=20, isolate views_used=20)",
}

# --------------------------------------------------------------------------- isolation: PROXY
# Project face centroids of the recorded export source (world frame) into all 20 masks.
verts = np.asarray(iso.vertices, dtype=np.float64)
faces = np.asarray(iso.faces, dtype=np.int64)
centroids = verts[faces].mean(axis=1)
normals = np.asarray(iso.face_normals, dtype=np.float64)

mask_paths = sorted((RUN / "masks").glob("*.png"))
mask_index = {p.stem: p for p in mask_paths}
views = sorted(cams["views"], key=lambda v: v["image_name"])

inside_image = np.zeros((len(centroids), len(views)), dtype=bool)
inside_mask = np.zeros((len(centroids), len(views)), dtype=bool)
front_facing = np.zeros((len(centroids), len(views)), dtype=bool)
per_view_rows = []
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
    stem = Path(view["image_name"]).stem
    mask = np.asarray(Image.open(mask_index[stem]).convert("L")) > 0
    hit = mask[vi, ui]
    inside_image[:, j] = ok
    inside_mask[:, j] = ok & hit
    # front-facing: face normal points toward the camera centre
    centre = -R.T @ t
    facing = (normals @ (centre - centroids).T)[:, 1] if False else None
    dirs = centre[None, :] - centroids
    front_facing[:, j] = ok & (np.einsum("ij,ij->i", normals, dirs) > 0)
    per_view_rows.append({
        "image_name": view["image_name"],
        "projected_inside_image": int(ok.sum()),
        "inside_mask": int((ok & hit).sum()),
        "inside_mask_fraction": round(float((ok & hit).sum() / max(ok.sum(), 1)), 6),
    })

n_views_inside = inside_image.sum(axis=1)
eligible = n_views_inside >= 2
outside = inside_image & ~inside_mask
outside_fraction = np.where(inside_image, outside, False).sum(axis=1) / np.maximum(n_views_inside, 1)
bad50 = eligible & (outside_fraction >= 0.5)
iso_metrics = result["isolation"]
iso_metrics["reported"] = {
    "method": meta["isolation"]["method"],
    "faces_in": meta["isolation"]["faces_in"],
    "faces_out": meta["isolation"]["faces_out"],
    "faces_removed": meta["isolation"]["faces_in"] - meta["isolation"]["faces_out"],
    "faces_removed_fraction": round(
        (meta["isolation"]["faces_in"] - meta["isolation"]["faces_out"])
        / meta["isolation"]["faces_in"], 6),
    "components_in": meta["isolation"]["components_in"],
    "components_out": meta["isolation"]["components_out"],
    "plane_removed": meta["isolation"]["plane_removed"],
    "background_contamination_proxy": meta["isolation"]["background_contamination_proxy"],
    "support_mean_p50": meta["isolation"]["support_mean_p50"],
    "mask_support_percentiles": iso_report["mask_support"]["votes_percentiles"],
}
iso_metrics["independent_proxy"] = {
    "label": "PROXY",
    "method": "face-centroid projection into the 20 SAM masks; no occlusion test; "
              "in-sample (the same masks drove mask-vote isolation)",
    "faces": int(len(centroids)),
    "views": len(views),
    "faces_projecting_into_any_image_ge2_views": int(eligible.sum()),
    "coverage_of_faces": round(float(eligible.mean()), 6),
    "faces_outside_mask_ge50pct": int(bad50.sum()),
    "contamination_fraction_of_eligible": round(float(bad50.sum() / max(eligible.sum(), 1)), 6),
    "contamination_fraction_of_all_faces": round(float(bad50.sum() / len(centroids)), 6),
    "mean_outside_fraction": round(float(outside_fraction[eligible].mean()), 6),
    "front_facing_only": {
        "faces_with_ge2_front_facing_views": int((front_facing.sum(axis=1) >= 2).sum()),
        "contamination_fraction": round(
            float(((front_facing.sum(axis=1) >= 2)
                   & ((front_facing & ~inside_mask).sum(axis=1)
                      / np.maximum(front_facing.sum(axis=1), 1) >= 0.5)).sum()
                  / max((front_facing.sum(axis=1) >= 2).sum(), 1)), 6),
    },
    "per_view": per_view_rows,
}

# --------------------------------------------------------------------------- performance
stage_rows = []
for stats_path in sorted(RUN.rglob("stats*.json")):
    s = json.loads(stats_path.read_text(encoding="utf-8"))
    stage_rows.append({
        "stage": s.get("stage"),
        "runtime_s": s.get("runtime_s"),
        "peak_rss_mb": s.get("peak_rss_mb"),
        "peak_vram_mb": s.get("peak_vram_mb"),
        "peak_cpu_pct": s.get("peak_cpu_pct"),
        "peak_gpu_util_pct": s.get("peak_gpu_util_pct"),
        "status": s.get("status"),
        "started_at": s.get("started_at"),
        "path": stats_path.relative_to(RUN).as_posix(),
    })
stage_rows.sort(key=lambda r: (r["started_at"] or "", r["stage"] or ""))
p = result["performance"]
p["stages_reported"] = stage_rows
p["sum_of_measured_stage_runtimes_s"] = round(sum(r["runtime_s"] for r in stage_rows
                                                  if r["runtime_s"] is not None), 3)
p["peak_rss_mb"] = max(r["peak_rss_mb"] for r in stage_rows if r["peak_rss_mb"] is not None)
p["peak_vram_mb"] = max(r["peak_vram_mb"] for r in stage_rows if r["peak_vram_mb"] is not None)
p["vram_baseline_mb"] = 448.0
p["vram_peak_delta_mb"] = round(p["peak_vram_mb"] - p["vram_baseline_mb"], 1)
p["output_bytes_total"] = sum(entry["bytes"] for entry in result["provenance"]["final_files"].values())
p["run_tree_bytes"] = sum(f.stat().st_size for f in RUN.rglob("*") if f.is_file())
p["note"] = ("cameras was reused from a cached COLMAP model (0.16 s reported); the ~8 min "
             "SfM time is therefore NOT part of these numbers")
evaluation = json.loads((FINAL / "evaluation.json").read_text(encoding="utf-8"))
p["evaluation_json"] = {
    "export_runtime_s": evaluation.get("performance", {}).get("export_runtime_s"),
    "pipeline_total_runtime_s": evaluation.get("performance", {}).get("pipeline_total_runtime_s"),
    "peak_rss_mb": evaluation.get("performance", {}).get("peak_rss_mb"),
    "peak_vram_mb": evaluation.get("performance", {}).get("peak_vram_mb"),
    "note": "the pipeline's own totals; peak_rss_mb here is the export process peak, not the "
            "pipeline peak (detect is the real peak)",
}
p["export_stage_vs_evaluation_timer_s"] = {
    "stats_json_runtime_s": next((r["runtime_s"] for r in stage_rows if r["stage"] == "export"), None),
    "evaluation_json_export_runtime_s": evaluation.get("performance", {}).get("export_runtime_s"),
}

# Export encoding: indexed vs non-indexed (the export fix deduplicates vertices).
p["export_encoding"] = {
    "vertices": int(len(geom.vertices)),
    "faces": int(len(geom.faces)),
    "vertices_if_non_indexed": 3 * int(len(geom.faces)),
    "dedup_ratio_vertices_per_nonindexed": round(len(geom.vertices) / (3 * len(geom.faces)), 6),
    "glb_bytes": (FINAL / "object.glb").stat().st_size,
    "obj_bytes": (FINAL / "object.obj").stat().st_size,
    "bytes_per_face_glb": round((FINAL / "object.glb").stat().st_size / len(geom.faces), 3),
}

print(json.dumps(result, indent=2))

# Also write it directly: shell redirection on Windows can emit UTF-16.
(Path(__file__).resolve().parent / "_raw.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
