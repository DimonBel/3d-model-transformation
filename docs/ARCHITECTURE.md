# obj3d — Architecture and Stage Contracts (v1)

Status: **frozen for Phase 1** on 2026-12-03 (iteration 0).
Owner: developer. Modules under `src/obj3d/**` follow the module layout in §1.2; the backend directory
`src/obj3d/reconstruction/backends/**` is owned by the reconstruction specialist and this document is the
contract they implement against.

This document is self-contained: every artefact path is relative to `output/` unless stated.

Scope of this iteration: **design only — no pipeline code was written.** Every literal code block in
§3 is the exact text that will be committed to `src/obj3d/reconstruction/base.py` in Phase 1.

---

## 0. Design constraints (why the architecture looks like this)

| Constraint | Source | Architectural consequence |
|---|---|---|
| One target object, not the scene | spec §2 | every stage is object-scoped; masks are first-class inputs from stage 3 onward |
| Cameras from **original** images | spec §5, developer brief | SfM never sees segmented/cropped images; masks only *restrict features* (`--ImageReader.mask_path`) |
| 4 GB VRAM, 15.8 GB RAM, 4C/8T | measured on the reference workstation | small models, batch 1, ≤2000 px SfM/MVS, dense stage optional, one model resident at a time |
| Stages runnable alone, cached, resumable | spec §9, AGENTS §4 | file-based stage contracts under `output/`, config-hash cache, per-stage `stats.json` |
| P1 must not need GPU-only extras | AGENTS §4 | `base` extras run the whole P1 path on CPU (COLMAP `nocuda` + sparse/Delaunay mesh) |
| Reproducibility | spec §11 | content hashes, seeds, pinned versions, JSONL logs, `metadata.json` with config hash |
| One developer in Phase 1 | task, PLAN.md | COLMAP-only P1; OpenMVS deferred; no second SfM/inference stack |

---

## 1. System diagram and stage order

### 1.1 Data flow

```
                        data/<scene>/*.jpg  (read-only)
                                  │
                    ┌─────────────▼─────────────┐
    stage 1         │  ingest                   │  manifest.json + index.json (view order)
                    └─────────────┬─────────────┘
                                  │  views, EXIF, quality, duplicate groups
                    ┌─────────────▼─────────────┐
    stage 2         │  detect                   │  ALL candidate boxes per image
                    │  text | category | click  │  original-pixel [x0,y0,x1,y1]
                    └─────────────┬─────────────┘  + selection.json (user confirmation)
                    ┌─────────────▼─────────────┐
    stage 3         │  identity                 │  seed instance: accepted / rejected /
                    │  DINOv2 + SIFT vs. seed   │  ambiguous — appearance only, no poses yet
                    └─────────────┬─────────────┘
                    ┌─────────────▼─────────────┐
    stage 4         │  segment (SAM 2)          │  masks/<img>.png, 255=object, original H×W
                    │                           │  masks.json: CLEAN|PARTIAL|OCCLUDED|ABSENT
                    └─────────────┬─────────────┘
                    ┌─────────────▼─────────────┐
    stage 5         │  preprocess               │  active flags (ABSENT → inactive "no_mask"),
                    │                           │  coverage/overlap, optional undistort pairs
                    └─────────────┬─────────────┘
                    ┌─────────────▼─────────────┐
    stage 6         │  cameras (COLMAP)         │  poses on ORIGINAL images
                    │  SIFT→match→map→BA        │  camera_models.json (schema §3.3)
                    └─────────────┬─────────────┘
                    ┌─────────────▼─────────────┐
    stage 7         │  identity_recheck         │  shares ≥N 3D tracks with the seed + mask
                    │  geometric recheck        │  agreement → rewritten identity.json
                    └─────────────┬─────────────┘
                    ┌─────────────▼─────────────┐
    stage 8         │  reconstruct  (backend)   │  ReconstructionInput → ReconstructionResult
                    │  photogrammetry |        │  points.ply / mesh.ply — PRE-isolation
                    │  gaussian | ai            │
                    └─────────────┬─────────────┘
                    ┌─────────────▼─────────────┐
    stage 9         │  isolate                  │  visibility test + mask vote → isolated_mesh.ply
                    │  visibility + mask vote   │  object_points.ply, isolation_report.json
                    └─────────────┬─────────────┘
                    ┌─────────────▼─────────────┐
    stage 10        │  export                   │  consumes isolated_mesh.ply when isolate ran
                    └─────────────┬─────────────┘  object.glb/.obj+.mtl/.ply + metadata.json
                                  ▼
                          output/final/
```

Order is fixed: `ingest → detect → identity → segment → preprocess → cameras → identity_recheck →
reconstruct → isolate → export`. Three deliberate properties:

1. **cameras runs on original images.** Segmentation must not influence camera estimation geometry;
   masks are passed to COLMAP only as a feature-extraction restriction, and the stage retries
   full-frame if the masked run registers too few images (`cameras.fallback_full_frame`).
2. **Identity is decided twice**: an appearance pass (`identity`, before
   masks, because SAM needs a box) and a geometric pass (`identity_recheck`, after SfM, because
   "shares 3D tracks with the seed" is the only signal that distinguishes two identical instances).
   The second pass is a first-class stage with its own cache key — not a boolean flag. When it changes
   a decision, `run` executes a **second, partial `segment` wave** for the changed views
   (`obj3d segment --changed-only`) before `reconstruct`; masks of unchanged views are untouched and
   their per-image cache keys still match, so the DAG stays acyclic per artefact.
3. **`export` never reads the pre-isolation mesh while `isolate.enabled`**. The
   backend writes `mesh.ply`; `isolate` derives `isolated_mesh.ply`; export consumes the derived
   artefact, and the stage fails loudly if it cannot prove that provenance (§2 row 10, §11.3).
4. **A held-out view set narrows stages 4–10 only, never SfM** (benchmark
   PROTOCOL §3.2). `cameras` registers every image, including held-out ones; `segment`, `preprocess`,
   `reconstruct`, `isolate` and `export` resolve the exclusion list and never open an excluded view's
   image or mask (§5.2 "Held-out exclusion"). The pipeline records the effective per-view usage so the
   benchmark can *verify* the exclusion instead of trusting it.

### 1.2 Module map

```
src/obj3d/
  __init__.py
  cli.py                    Typer/click app: run|ingest|detect|identity|segment|preprocess|cameras|
                            identity-recheck|reconstruct|isolate|export|select|confirm|doctor|
                            status|cache
  config.py                 layered YAML load, deep merge, validation, config hash
  context.py                RunContext: paths, logger, device, rng, cache, profiler, free_gpu()
  contracts.py              StageResult, StageSpec, stats.json writer, cache key computation
  errors.py                 Obj3dError hierarchy, exit-code mapping
  profiling/                meters.py (RSS/VRAM/CPU/GPU sampling), stats.py
  ingest/                   exif.py, quality.py, duplicates.py, manifest.py, stage.py
  detect/                   backends/{grounding_dino,yoloe,yolo,manual}.py, boxes.py (original-
                            pixel rescale), selection.py, stage.py
                            identity/{embedding.py, local_features.py, match.py, recheck.py}, stage.py
  segment/                  backends/{sam2,mobilesam,box}.py, qa.py, masks_json.py, stage.py
  preprocess/               filter.py, coverage.py, undistort.py, stage.py
  cameras/                  colmap.py, models.py (camera_models.json), report.py, stage.py
  reconstruction/
    base.py                 ← frozen contract (§3, developer-owned)
    runner.py               builds ReconstructionInput, dispatches, normalises the result,
                            routes mesh.ply → isolate → isolated_mesh.ply
    backends/               ← recon-specialist only
      photogrammetry/       colmap_patchmatch (P1), colmap_sparse_delaunay (CPU fallback)
      gaussian/             gsplat / thesis 3DGS (P3)
      ai/                   hunyuan3d (P4)
  isolate/                  support.py (mask votes), visibility.py (rasterised z-buffer),
                            plane.py (RANSAC ground/pedestal), components.py (support, not size),
                            up.py (plane x camera consensus), io.py, stage.py
  export/                   upstream.py (provenance assertion), up.py (up estimate),
                            mesh.py, texture.py, gltf.py, obj.py, metadata.py, evaluate.py, stage.py
  utils/                    imageio.py, geometry.py, paths.py, hashing.py
```

### 1.3 Stage module contract (every stage)

```python
# src/obj3d/contracts.py  (sketch, Phase 1)
@dataclass
class StageResult:
    stage: str
    status: Literal["ok", "skipped", "failed", "needs_confirmation"]
    stats: dict[str, Any]          # serialised to output/<stage>/stats.json
    outputs: list[Path]            # declared artefacts, all inside output/
    message: str = ""
    error: str | None = None

def run(cfg: dict[str, Any], ctx: RunContext) -> StageResult: ...
```

Rules every stage obeys:

- **Reads** only `data/**` (read-only), `configs/**`, `output/**` from earlier stages, `weights/**`.
- **Writes** only inside `output/` (plus `weights/` downloads, and the documented
  `paths.scratch` exception if it is ever enabled).
- Writes `output/<stage>/stats.json` on success *and* on failure (with `status: "failed"`).
- Writes `output/<stage>/_stage.json` (cache record: `cache_key`, versions, timestamps, git commit).
- Never deletes rows from `output/datasets/index.json` — it flips `active: false` (§4).
- Is importable and runnable on its own: `python -m obj3d.cli <stage>` or `obj3d <stage>`.
- Frees GPU memory before returning (`ctx.free_gpu()`).

---

## 2. Per-stage contract table

Paths are relative to `output/`. `cache key inputs` are the *additional* inputs beyond the stage's own
config subtree (§7 defines the hash formula).

Every stage's `stats.json` additionally carries `views_used` (image names whose pixels contributed to
that stage's output) and `views_excluded` (the held-out names it deliberately skipped) —
read by the benchmark's leak check (§5.2, §8.2).

| # | Stage / module | Input files | Output files (under `output/`) | Config keys | Cache key inputs | `stats.json` fields | Resumability | Failure modes |
|---|---|---|---|---|---|---|---|---|
| 1 | **ingest** `obj3d.ingest` | `data/<scene>/**` images (read-only) | `datasets/manifest.json`, `datasets/index.json`, `datasets/stats.json` | `ingest.*` | per-image `sha256` + size; `ingest.*` | `n_images`, `n_duplicate_groups`, `n_undecodable`, `n_low_resolution`, `format_histogram`, `runtime_s`, `peak_rss_mb` | per-image: already-hashed files are reused | no images found; unsupported/undecodable format; EXIF-less (warning only); all images filtered |
| 2 | **detect** `obj3d.detect` | `datasets/index.json`, originals, `detections/selection.json` (if manual) | `detections/selection.json` (written or confirmed), `detections/candidates.json`, `detections/contact_sheet.jpg` — **boxes in original pixels + `image_width`/`image_height`** | `detect.*`, `run.target` | `index.json` hash (active views), `run.target`, `detect.*`, model file `sha256` | `n_views`, `n_candidates`, `candidates_per_view`, `mean_score`, `runtime_s`, `peak_vram_mb`, `sampler` | per-image: cached candidate boxes keyed by image `sha256` | weights missing (exit 5); prompt matches nothing; model OOM at chosen size (auto-downscale then fail); box outside the image after rescale (clip + log, never write) |
| 3 | **identity** `obj3d.detect.identity` | `detections/candidates.json`, originals, `datasets/index.json` | `detections/identity.json`, `detections/contact_sheet_identity.jpg` | `identity.*` (no geometric key — the recheck is stage 7) | candidates hash, per-candidate embedding cache keys, `identity.*` | `n_candidates_in`, `n_accepted`, `n_rejected`, `n_ambiguous`, `mean_appearance_sim`, `mean_local_inliers`, `runtime_s` | per-candidate embeddings cached by (image sha, box, embedder) | no seed instance confirmable → exit 5; all candidates ambiguous → exit 5; feature matcher unavailable |
| 4 | **segment** `obj3d.segment` | `detections/identity.json`, originals | `masks/<stem>.png` (canonical: 255=object, original H×W), `masks/masks.json` (schema in §2.3, incl. `mask_state` enum with `ABSENT`), `masks/segmented/<stem>.jpg`, `masks/stats.json` | `segment.*` | accepted-set hash, `segment.*`, model `sha256` | `n_masks`, `n_absent`, `mean_stability`, `mean_area_ratio`, `n_low_quality`, `n_occluded`, `mean_temporal_iou`, `runtime_s`, `peak_vram_mb` | per-image: existing mask + unchanged input hash is reused; ABSENT views are recorded, not skipped silently | SAM OOM at 1024 (downscale + retry); empty mask → `ABSENT` (not an error); mask leaks into background (QA flag, not failure) |
| 5 | **preprocess** `obj3d.preprocess` | `datasets/index.json`, `masks/masks.json`, originals, masks | updated `datasets/index.json` (`active` flags incl. `drop_reason: "no_mask"` for `ABSENT` views), `datasets/images_undistorted/*`, `datasets/masks_undistorted/*` (only when `preprocess.undistort: true`), `datasets/preprocess.json` | `preprocess.*` | ingest key + masks key + `preprocess.*` | `n_views_in`, `n_views_out`, `n_absent`, `drop_reasons` (dict), `coverage_deg`, `coverage_gaps`, `mean_pair_overlap`, `runtime_s` | pure function of its inputs → replayable | <`min_views` survive → hard fail with per-reason counts; zero overlap |
| 6 | **cameras** `obj3d.cameras` | `datasets/index.json` (originals + active flags), `masks/*` (only as `--ImageReader.mask_path`, consumer-copy polarity §3.3), EXIF priors | `cameras/sparse/0/{cameras,images,points3D}.bin`, `cameras/colmap.db`, **`cameras/camera_models.json` (schema §3.3)**, `cameras/report.json`, `cameras/stats.json` | `cameras.*`, `run.threads` | preprocess key, `cameras.*`, COLMAP exe version + build flags string | `n_input`, `n_absent_skipped`, `n_registered`, `registered_fraction`, `mean_reproj_err_px`, `median_reproj_err_px`, `n_points3d`, `mean_track_length`, `failed_images`, `fallback_used`, `runtime_s`, `peak_rss_mb` | resumable at COLMAP's own granularity (`database.db` reuse); `--force cameras` wipes `cameras/sparse` | binary missing/wrong CUDA build (exit 4); registered % < threshold (fail after one fallback attempt); degenerate/planar motion; crash → COLMAP log tail captured |
| 7 | **identity_recheck** `obj3d.detect.identity.recheck`  | `detections/identity.json`, `cameras/camera_models.json`, COLMAP `sparse/0/points3D` tracks, `masks/masks.json` + masks | rewritten `detections/identity.json` (adds `decision`, `evidence.track_overlap`, `evidence.mask_agreement`, `stage: "recheck"`), `detections/identity_recheck.json` (per-candidate evidence), `detections/contact_sheet_recheck.jpg` | `identity.recheck.{enabled,min_track_overlap,min_mask_agreement}` | cameras key + identity key + `sha256(points3D.bin)` | `n_candidates`, `n_confirmed`, `n_revoked`, `n_newly_accepted`, `n_ambiguous`, `mean_track_overlap`, `runtime_s` | pure function of tracks+masks → replayable; re-running never re-runs SfM | `identity.recheck.enabled: false` → stage is `skipped` and identity.json stays authoritative; <`min_track_overlap` for every candidate → exit 5 (needs confirmation); seed view itself unregistered → exit 3 with the camera report |
| 8 | **reconstruct** `obj3d.reconstruction.runner` | `cameras/camera_models.json`, `cameras/sparse/0`, originals **or** `datasets/images_undistorted`, canonical masks, `datasets/manifest.json` | `reconstructions/<backend>/run.json`, `…/points.ply`, `…/mesh.ply` (**pre-isolation**), `…/textures/*`, `…/work/**` (incl. COLMAP dense `depth_maps/` when produced), `…/stats.json` | `reconstruction.*` (subtree for the chosen backend) | cameras key + masks key + preprocess key + `reconstruction.*` + backend `version` | `num_points`, `num_vertices`, `num_faces`, `num_textures`, `texture_pixels`, `mask_inlier_fraction`, `runtime_s`, `peak_rss_mb`, `peak_vram_mb`, `backend_iters` | backend-defined; runner keeps completed artefacts and refuses to overwrite unless forced | backend raises `ReconstructionError`; GPU OOM; empty cloud; mesh has 0 faces; **mask smoke test fails (`mask_inlier_fraction < 0.95`) → abort before meshing** |
| 9 | **isolate** `obj3d.isolate`  | `reconstructions/<backend>/{mesh.ply,points.ply}`, COLMAP dense depth maps from `…/work/dense/stereo/depth_maps/` **or** a z-buffer of the current mesh, `cameras/camera_models.json`, canonical masks, `datasets/index.json` | `reconstructions/<backend>/isolated_mesh.ply` (**the export input**), `pointclouds/object_points.ply`, `pointclouds/isolation_report.json`, `pointclouds/stats.json`; for point-only backends it also meshes (`isolate/remesh.py`) into `isolated_mesh.ply` — meshing is **developer-owned here, not the backend's** | `isolate.*` (`visibility.*`, `mask_vote.*`, `plane.*`, `components.*`) | reconstruct key + `isolate.*` + `sha256(depth_maps)` when dense depth is the source | `points_in`, `points_kept`, `kept_by_visibility`, `kept_by_mask_vote`, `keep_ratio`, `n_components_in`, `n_components_out`, `largest_component_faces`, `plane_removed`, `plane_inliers`, `runtime_s` | idempotent; recomputed from the backend cloud | <`min_points` survive → fail; `depth_source: dense_depth` but no depth maps → fail with the exact missing path; every point rejected (mask/polarity bug upstream) → fail, never "keep all" |
| 10 | **export** `obj3d.export`  | `reconstructions/<backend>/isolated_mesh.ply` when `isolate.enabled`, else `reconstructions/<backend>/mesh.ply`; textures; `cameras/camera_models.json`; `datasets/manifest.json`; `pointclouds/sparse.ply` (up estimate) | `final/object.glb`, `final/object.obj`, `final/object.mtl`, `final/object_texture_0.png`, `final/object.ply`, `final/metadata.json`, `final/evaluation.json`, `final/preview.png`, `final/stats.json` | `export.*` (incl. `up_confidence_min`, `up_estimation.*`) | (isolate key when enabled, else reconstruct key) + `export.*` + exporter version | `n_vertices`, `n_faces`, `n_materials`, `glb_bytes`, `texture_pixels`, `bbox_size`, `up_confidence`, `up_applied`, `texture_reprojected`, `geometry_source`, `runtime_s` | idempotent, overwrites `final/` atomically (temp dir + rename) | non-manifold only (warning); no texture at all; GLB validation failure (atomic abort, old `final/` preserved); **provenance assertion fails — resolved geometry input is not `isolated_mesh.ply` while `isolate.enabled` → exit 3 before writing anything** |

### 2.1 Output tree (exact)

```
output/
  logs/run-<UTC timestamp>-<pid>.jsonl
  run_manifest.json                   # effective per-view usage per stage, for the leak check (§5.2)
  .cache/stage_hashes.json            # cache records, see §7
  datasets/
    manifest.json                     # one entry per input image: paths, sha256, EXIF, quality, dup group
    index.json                        # SINGLE SOURCE OF TRUTH for view order (§4); never mutated by exclusion
    viewset.json                      # resolved downstream view set: excluded / held_out rows
    preprocess.json                   # drop reasons (incl. "no_mask", "held_out"), coverage, overlap
    images_undistorted/<stem>.png|jpg # only if preprocess.undistort
    masks_undistorted/<stem>.png      # only if preprocess.undistort (never the canonical masks)
    stats.json
  detections/
    selection.json                    # user's confirmed target; boxes in ORIGINAL pixels
    candidates.json                   # every box per image, original pixels + image_width/height
    identity.json                     # per-candidate: accepted|rejected|ambiguous + evidence;
                                      #   rewritten by identity_recheck (stage 7)
    identity_recheck.json             # track-overlap / mask-agreement evidence per candidate
    contact_sheet.jpg                 # all candidates with ids, for human confirmation
    contact_sheet_identity.jpg        # accepted (green) / ambiguous (amber) / rejected (red)
    contact_sheet_recheck.jpg         # accepted set after the geometric recheck
    stats.json
  masks/
    <stem>.png                        # CANONICAL: 255=object, 0=else, SAME HxW as the original
    masks.json                        # per-view QA + mask_state enum, schema §2.3
    segmented/<stem>.jpg              # preview only: object composited on white
    stats.json
  cameras/
    colmap.db                         # COLMAP database (features/matches), for resume
    sparse/0/{cameras,images,points3D}.bin
    camera_models.json                # per-view K/R/tc, schema §3.3
    report.json                       # registered %, reproj error, failures+reasons
    logs/colmap-*.log
    stats.json
  pointclouds/
    sparse.ply                        # exported from cameras/sparse/0 (also the  up source)
    fused.ply                         # dense fusion output (if dense ran)
    object_points.ply                 # after isolate
    isolation_report.json             # visibility/mask-vote/plane/component evidence
    stats.json
  reconstructions/
    photogrammetry/
      run.json                        # backend, version, contract_version, input hash, config, metadata
      points.ply                      # backend output, PRE-isolation
      mesh.ply                        # backend output, PRE-isolation (never read by export)
      isolated_mesh.ply               # written by isolate; THIS is export's input
      textures/  work/**  stats.json
    gaussian/…
    ai/…
  final/
    object.glb
    object.obj  object.mtl  object_texture_0.png
    object.ply
    metadata.json
    evaluation.json
    preview.png
    stats.json
```

### 2.2 Final artefact contract (renderer-ready)

**Geometry provenance is part of the contract.** `object.*` is built from
`reconstructions/<backend>/isolated_mesh.ply` whenever `isolate.enabled`; with isolation disabled the
files carry `geometry.source` = `mesh.ply` and `"isolation": null`. Export records the resolved source
path and its SHA-256 in `metadata.json.geometry` and aborts (exit 3) if the resolved input is not the
isolated artefact while isolation is enabled — see the assertion in §11.3.

| File | Required | Contents / invariants |
|---|---|---|
| `object.glb` | **yes** | binary glTF 2.0, **+Y up only when the up estimate was applied** (§2.2.1), object centred at the origin, **textures embedded** (baseColorTexture inside the GLB), no lights, no camera, no ground. Built from the isolated mesh when `isolate.enabled`. Must load with `trimesh.load()` and in Blender/any glTF viewer. |
| `object.obj` + `object.mtl` + `object_texture_0.png` | yes | same geometry, `mtllib object.mtl`, `usemtl material_0`, relative texture filename so the triplet is portable. |
| `object.ply` | yes | binary little-endian, vertices+faces, vertex colours allowed, no cameras. |
| `object_closed.ply` | yes | geometry-only verification artefact: position-welded (UV/normal seams merged), untextured PLY; `is_watertight` on this file is the topology check. |
| `metadata.json` | yes | see below. |
| `evaluation.json` | yes | proxies + error metrics, each labelled; `"ground_truth": false` unless real GT geometry was supplied. |
| `preview.png` | optional | 1024² render of the GLB on a neutral background, for human QA only. |

`metadata.json` required keys (export writes all of them; unknown values are `null`, never invented;
`isolation` is `null` when the stage did not run):

```json
{
  "schema_version": 1,
  "created_at": "2026-12-03T12:00:00Z",
  "dataset": "street1",
  "target": {"prompt": "red car", "category": null, "seed_image": "IMG_0042.jpg",
             "seed_box": [812,340,1460,1010], "box_space": "original_pixels"},
  "method": {"backend": "photogrammetry", "backend_version": "0.1.0",
             "pipeline": "photogrammetry_isolated",
             "contract_version": "1.2.0", "config_hash": "sha256:…",
             "code_commit": "3f2a9c1d4e5b", "code_commit_error": null,
             "code_commit_repository": "3d-model-transformation",
             "code_commit_source": "git rev-parse --short=12 HEAD in the pipeline checkout"},
  "units": {"scale": "metric|estimated|unscaled", "metres_per_unit": 1.0, "output_up_axis": "Y"},
  "up": {"world_up": [0.0, 0.0, 1.0], "up_confidence": 0.0,
         "up_axis_estimated": false, "applied": false},
  "geometry": {"source": "reconstructions/photogrammetry/isolated_mesh.ply",
               "source_sha256": "…", "after_isolation": true,
               "vertices": 0, "faces": 0, "components": 1, "is_watertight": false},
  "texture": {"count": 1, "max_size": 2048, "coverage": 0.0, "reprojected": false},
  "bounds": {"min": [0,0,0], "max": [0,0,0], "centre": [0,0,0], "size": [0,0,0]},
  "cameras": {"registered": 44, "input": 50, "mean_reproj_err_px": 0.0},
  "source_images": [{"name": "IMG_0042.jpg", "sha256": "…", "used": true}],
  "isolation": {"visibility": "dense_depth", "mask_votes": true, "components_removed": 0,
                "plane_removed": false, "kept_ratio": 0.0},
  "mask_undistort": {"method": "colmap_image_undistorter", "source": "masks/*.png",
                     "size": [1600, 1200], "polarity_verified": false},
  "versions": {"python": "3.12.10", "numpy": "…", "torch": "…", "colmap": "4.2.1"},
  "warnings": []
}
```

`evaluation.json` required keys: `object_isolation` (`background_contamination_proxy`,
`mask_iou_vs_render_proxy`, `component_count`), `cameras` (`registered_fraction`,
`mean_reprojection_error_px`), `geometry` (`completeness_proxy`, `accuracy_proxy`, `normal_consistency`,
`chamfer_distance` when real GT exists), `rendering` (`psnr`/`ssim` only if GT renders exist),
`performance` (`export_runtime_s`, `pipeline_total_runtime_s`, `pipeline_total_source`,
`pipeline_runtime_by_stage_s`, `peak_rss_mb`, `peak_vram_mb`, `output_bytes`), and a top-level
`"proxy_metrics_do_not_prove_geometric_accuracy": true`.

**Export memory.** Photogrammetry meshes are often non-indexed (three vertices per triangle). The
loader welds exactly identical position(+UV) vertices, preserving seams, and the OBJ writer streams
chunks instead of materialising every line. On the 230,741-face test mesh this changed the full
export stage from 190 s / 9.6 GB RSS and a 16.4 MB GLB to 25.6 s / 647 MB RSS and a 6.35 MB GLB
(OBJ 68.8 MB -> 26.3 MB); geometry bounds were identical. `metadata.geometry.welding` records the
before/after counts, and `geometry.components` is a position-welded topology count (UV seams are
not topological separations).


**Watertight semantics (iteration 2).** A textured GLB/OBJ keeps one vertex per UV/normal corner,
so `trimesh`'s `is_watertight` on the delivered file can be `false` even when the surface is closed:
the seams are real vertex splits, not holes. Export therefore measures topology on a
position-welded copy and records both views:

* `geometry.watertight` / `geometry.is_watertight` - measured after welding positions (UV/normal
  seams merged), together with `boundary_edges`, `nonmanifold_edges`, `euler`, `welded_vertices`
  and `winding_consistent`;
* `geometry.verification_ply` - `object_closed.ply`, a geometry-only, position-welded, untextured
  PLY written next to the textured deliverables. Loading that file and testing `is_watertight`
  verifies the geometry independently of the texturing vertex splits;
* `mesh.quality` and `mesh.verification_artefact` - the same evidence in a stable block.

`isolate.hole_fill` (default **off**) closes open boundary loops with a centroid fan. Every filled
face is **inferred, never measured**: `isolate/report.json` stores `hole_fill`
(`loops_found`/`loops_filled`, `faces_added`, `watertight_before`/`_after`,
`boundary_edges_before`/`_after`, `filled_bbox`, `filled_fraction_of_output`, `inferred: true`), and
`metadata.json` repeats the summary and adds a warning. A closed shell is not proof that every
patch was observed; the inferred fraction and the contamination proxy are the honest bounds.
The coverage profiles (`configs/profiles/coverage66*.yaml`) enable `hole_fill` only for the
reported 66-view run, and record why sequential matching plus loop detection is unavailable
without a COLMAP vocabulary tree.

#### 2.2.1 Orientation rule

`world_up` is estimated from the dominant plane of `pointclouds/sparse.ply` (RANSAC, see
`export.up_estimate` in §5.2). Export rotates the geometry so `world_up → +Y` **only** when
`up_confidence ≥ export.up_confidence_min` (default 0.6); then `up.applied = true` and
`units.output_up_axis = "Y"`. Below the threshold the world frame is preserved, `up.applied = false`,
`up_axis_estimated = false`, and `object.glb` is documented as *not* Y-up. A failed estimate is visible
in metadata instead of silently tipping the object over — `metadata.json` never claims an orientation it
did not apply, and no fixed `-90° X` conversion is ever applied to the arbitrary world frame.

### 2.3 `masks/masks.json` schema

The canonical mask index. One row per **view** in `index.json` (including views with no mask), so the
file is a complete join table and `ABSENT` is a first-class state, not a missing row.

```json
{
  "schema_version": 1,
  "mask_space": "original_pixels",
  "dtype": "uint8",
  "foreground_value": 255,
  "params": {"backend": "sam2", "model": "facebook/sam2.1-hiera-small",
             "points_per_side": 16, "stability_score_min": 0.90, "dilate_for_sfm_px": 12},
  "counts": {"clean": 44, "partial": 4, "occluded": 2, "absent": 0, "held_out": 5},
  "views": [
    {
      "view_id": 0,
      "image_name": "IMG_0042.jpg",
      "image_width": 4032,
      "image_height": 3024,
      "mask_path": "masks/IMG_0042.png",
      "mask_sha256": "…",
      "mask_state": "clean",
      "drop_reason": null,
      "stability_score": 0.0,
      "area_ratio": 0.0,
      "box_ioa": 0.0,
      "temporal_iou": 0.0,
      "source": "sam2",
      "reason": null
    }
  ]
}
```

Rules:

- `mask_state` ∈ `{"clean","partial","occluded","absent"}` — the same enum as
  `base.MaskState`. `absent` rows have `mask_path: null`, `area_ratio: 0.0`, and a
  `reason` such as `"no_detection"` or `"empty_mask"`.
- `drop_reason` ∈ `{null, "no_mask", "held_out"}`. A **held-out** row has `mask_state: null`,
  `mask_path: null`, `drop_reason: "held_out"` — it is skipped by benchmark policy, not because the
  object is missing. `mask_state` may be `null` **only** in that case.
- `preprocess` deactivates every `absent` view with `active: false`, `drop_reason: "no_mask"`, and
  those views never enter `ReconstructionInput.views` (§3.1). They still count in
  `index.json` and in benchmark view totals. Held-out views are excluded the same way but by the
  `held_out` reason, and `index.json` itself is not touched (§5.2).
- `box_ioa` (intersection over box area) is computed **against an original-pixel box** (§2.4), which is
  what makes `segment.area_vs_box` a like-for-like comparison.
- `temporal_iou` is against the nearest accepted view by azimuth; `null` when only one view exists.
- Consumer-specific COLMAP copies are **not** stored here and never overwrite `mask_path` (§3.3).

### 2.4 Detection box contract

Every box in `detections/candidates.json`, `detections/identity.json` and
`detections/selection.json` is an **original-pixel** rectangle plus the image size it belongs to:

```json
{"image_name": "IMG_0042.jpg", "image_width": 4032, "image_height": 3024,
 "box": [812, 340, 1460, 1010], "score": 0.0, "label": "car", "source": "grounding_dino"}
```

- `box = [x0, y0, x1, y1]` are continuous pixel coordinates with the origin at the top-left **corner**
  of the image (same convention as §3), `0 ≤ x0 < x1 ≤ image_width`, `0 ≤ y0 < y1 ≤ image_height`.
- The detector runs at `detect.max_image_size` (default 1024 long side) and **rescales back to original
  pixels before writing**; `boxes.py` is the only place that scale factor exists. Nothing downstream may
  guess a scale from `image_width` alone.
- `obj3d select --box x0,y0,x1,y1` rejects a box outside the image dimensions (exit 2) instead of
  clipping it silently.
- SAM 2 is prompted with these same numbers, and `area_vs_box` compares mask pixels to box area in the
  same original-pixel space.

---

## 3. `src/obj3d/reconstruction/base.py` — frozen backend contract

This is the literal file content for Phase 1 (version `1.1.0`, the iteration-0 fix pass: `MaskState.ABSENT`,
canonical-mask/consumer-copy rules, the result→export mapping, up-axis ownership). recon-specialist implements
`ReconstructionBackend` subclasses in `src/obj3d/reconstruction/backends/**`; changes to this file go
through a change request and a `CONTRACT_VERSION` bump.

```python
"""obj3d.reconstruction.base — the frozen reconstruction-backend contract.

Owner: developer. Frozen 2026-12-03; contract version 1.2.0.
1.1.0 = iteration-0 fix pass after review: MaskState.ABSENT, canonical-mask and
consumer-copy rules, ABSENT views forbidden here, the result->export
mapping, and up-axis ownership moved to export.
1.2.0 = 2026-12-04, requested by the reconstruction specialist
(requested by the reconstruction specialist): adds
``ReconstructionInput.sparse_model_dir`` (COLMAP dense stereo cannot pick source
images or depth ranges without shared 3D tracks) and
``ReconstructionResult.auxiliary_paths`` (OBJ/MTL and similar artefacts the
runner may copy verbatim). Both are optional, so 1.1.0 backends keep working.

COORDINATE AND UNIT CONVENTIONS (normative)
-------------------------------------------
World frame: the COLMAP SfM frame unless ``ReconstructionInput.scale`` says
otherwise. It is right-handed; its origin and orientation are arbitrary unless a
gravity/scale prior was applied upstream.

Camera frame (OpenCV convention, as COLMAP uses): x right, y down, z forward.
Extrinsics are **world-to-camera** in contract v1:

    X_cam = R_wc @ X_world + t_wc          # R_wc (3,3), t_wc (3,)
    C_world = -R_wc.T @ t_wc               # camera centre in world coordinates

Projection (identical for all camera models with fx, fy, cx, cy):

    u = fx * (X_cam.x / X_cam.z) + cx
    v = fy * (X_cam.y / X_cam.z) + cy

Pixel coordinates: (0, 0) is the top-left *corner* of the top-left pixel, so the
centre of pixel (col, row) is at (col + 0.5, row + 0.5). Same convention as
COLMAP. Image size (width, height) is the ORIGINAL image size, never a resized one.

Masks (canonical form, one and only one): PNG, ``uint8``, shape
``(height, width)`` of the ORIGINAL image, **255 = the target object,
0 = everything else**, never resized, cropped or rotated. This is the only mask
representation defined by this contract.

  * A consumer that needs another pixel grid - COLMAP's undistorter, a network
    input at 1024 px, a resized dense workspace - must remap the canonical mask
    itself and write its own copy (``mask_dir`` is read-only for backends).
  * Third-party consumer polarity is **per consumer and never assumed**
    (``--ImageReader.mask_path`` for feature extraction vs
    ``--StereoFusion.mask_path`` for dense fusion may differ, including whether
    non-zero means keep or drop). It is established against the installed build
    and recorded, not guessed.
  * Dilate/erode is the caller's job. Every remap/resize is recorded in
    ``ReconstructionResult.metadata['mask_undistort']`` as
    ``{method, source, size, polarity_verified}`` and, for other resizes, in
    ``metadata['internal_resize']``.

Length unit: metres when ``scale is ScaleStatus.METRIC`` (then
``metres_per_unit == 1.0``). ``ESTIMATED`` means metric after a prior, in which
case ``metres_per_unit`` converts world units to metres. ``UNSCALED`` means the
numbers are SfM-arbitrary; backends must still be self-consistent.

Orientation: the world frame has **no known up direction**. A backend must not
re-orient, rotate to +Y, or "fix" gravity. ``export`` estimates up from the
sparse cloud and applies it only above a confidence threshold.
A backend may resize images internally, provided the mapping is recorded in
``ReconstructionResult.metadata['internal_resize']``.

Sparse model (contract 1.2.0): ``sparse_model_dir`` points at the COLMAP sparse
model produced by the cameras stage (``cameras.bin``/``images.bin``/
``points3D.bin`` or the ``.txt`` equivalents). It is **read-only**. It exists
because COLMAP's dense stereo needs shared 3D tracks to pick source images and
depth ranges; without it PatchMatch writes no depth maps. ``None`` means the
stage produced no sparse model, and the backend must fall back to its own seed
geometry **and say so** in ``warnings`` + ``metadata['sparse_source']`` — never
pretend it used SfM points it did not receive.

BACKEND OBLIGATIONS
-------------------
1. Read only the files referenced by the input; write only inside
   ``input.work_dir`` and to the paths reported in the result. ``image_dir``,
   ``mask_dir`` and ``sparse_model_dir`` are read-only.
2. ``input.views`` contains only CLEAN / PARTIAL / OCCLUDED views. ABSENT views
   (object not in the frame) are removed by ``preprocess`` before this contract
   and must never appear. Ignore OCCLUDED views for photometric scoring; they
   may still contribute silhouettes.
3. Never let unmasked background geometry into the result silently: if the
   backend cannot honour masks, it must say so in ``warnings`` and set
   ``metadata['masking'] = 'none'``.
4. Report every artefact it produced; missing/empty files are a contract
   violation.
5. Free GPU memory before returning.
6. Do NOT write into ``output/final/`` and do NOT pre-apply isolation. The
   result is the raw reconstruction; isolation is a separate, developer-owned
   stage (see the mapping below).

RESULT -> EXPORT MAPPING (normative)
----------------------------------------
The backend never decides what is exported. The runner and the stages do:

    result.mesh_path        -> reconstructions/<backend>/mesh.ply     (PRE-isolation)
    result.point_cloud_path -> reconstructions/<backend>/points.ply   (PRE-isolation)
    isolate (enabled)       -> reconstructions/<backend>/isolated_mesh.ply
                             + pointclouds/object_points.ply
    export                  -> reads isolated_mesh.ply when
                             isolate.enabled, else mesh.ply
                             (point-only backends: isolate meshes
                             object_points.ply into isolated_mesh.ply;
                             meshing there is developer-owned, not the backend's)

``result.auxiliary_paths`` (OBJ/MTL, previews, per-command logs) are copied
verbatim by the runner so the artefacts survive, but they are **never** an export
input: only the paths above feed ``export``.

Export asserts that provenance and refuses to write ``final/`` when the resolved
geometry input is not the isolated artefact while isolation is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

CONTRACT_VERSION = "1.2.0"

Float3 = NDArray[np.float64]
Float33 = NDArray[np.float64]
"""Read-only views: backends must treat arrays as immutable."""


class ExtrinsicConvention(str, Enum):
    """Direction of the stored rigid transform."""

    WORLD_TO_CAM = "world_to_cam"
    CAM_TO_WORLD = "cam_to_world"


class ScaleStatus(str, Enum):
    """What the numbers in the world frame mean."""

    METRIC = "metric"
    ESTIMATED = "estimated"
    UNSCALED = "unscaled"


class MaskState(str, Enum):
    """Per-view usability of the object mask."""

    CLEAN = "clean"
    PARTIAL = "partial"      # object touches/exceeds the image border
    OCCLUDED = "occluded"    # a foreign surface covers part of the object
    ABSENT = "absent"        # object not in this frame; mask_path is null.
    # ABSENT views are deactivated by preprocess (drop_reason "no_mask") and must
    # never appear in ReconstructionInput.views - enforced in __post_init__ below.


@dataclass(frozen=True, slots=True)
class Intrinsics:
    """One physical camera (or one cluster of identical cameras from SfM)."""

    camera_id: int
    model: str                        # COLMAP model name, e.g. "SIMPLE_RADIAL", "PINHOLE", "OPENCV"
    width: int                        # original image width in pixels
    height: int                       # original image height in pixels
    params: tuple[float, ...]         # COLMAP parameter order for `model`
    K: Float33                        # 3x3 pinhole approximation, OpenCV convention
    distortion: tuple[float, ...] = ()  # empty when the images are already undistorted

    def __post_init__(self) -> None:
        if self.K.shape != (3, 3):
            raise ValueError(f"K must be 3x3, got {self.K.shape}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image size must be positive")

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])


@dataclass(frozen=True, slots=True)
class View:
    """One registered, object-segmented image handed to a backend."""

    view_id: int                      # 0..N-1, equals the position in ReconstructionInput.views
    image_id: int                     # COLMAP image_id
    camera_id: int
    image_name: str                   # original filename, e.g. "IMG_0042.jpg"
    image_path: Path                  # absolute path to the ORIGINAL image
    mask_path: Path                   # absolute path to masks/IMG_0042.png (canonical, 255=object)
    width: int
    height: int
    R_wc: Float33                     # world -> camera rotation
    t_wc: Float3                      # world -> camera translation
    mask_area_ratio: float = 1.0      # mask pixels / (width * height)
    mask_state: MaskState = MaskState.CLEAN
    quality: float = 1.0              # upstream view-quality score in [0, 1]

    def __post_init__(self) -> None:
        if self.R_wc.shape != (3, 3):
            raise ValueError(f"view {self.view_id}: R_wc must be 3x3, got {self.R_wc.shape}")
        if self.t_wc.shape != (3,):
            raise ValueError(f"view {self.view_id}: t_wc must be (3,), got {self.t_wc.shape}")
        if not 0.0 <= self.mask_area_ratio <= 1.0:
            raise ValueError(f"view {self.view_id}: mask_area_ratio out of range")

    @property
    def image_size(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def camera_center(self) -> Float3:
        """Camera centre in world coordinates."""
        return -self.R_wc.T @ self.t_wc

    def is_occluded(self) -> bool:
        return self.mask_state == MaskState.OCCLUDED.value


@dataclass(frozen=True, slots=True)
class DatasetMetadata:
    """Provenance the backend may quote in its own metadata."""

    dataset_name: str
    scene_dir: Path                   # data/<scene>, read-only
    manifest_path: Path               # output/datasets/manifest.json
    index_path: Path                  # output/datasets/index.json
    camera_report_path: Path          # output/cameras/report.json
    focal_priors: Mapping[str, float] = field(default_factory=dict)  # image_name -> fx in px
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReconstructionInput:
    """Everything a reconstruction backend is allowed to depend on."""

    dataset: DatasetMetadata
    image_dir: Path
    mask_dir: Path
    views: tuple[View, ...]                 # ordered by view_id, dense 0..N-1
    cameras: Mapping[int, Intrinsics]       # camera_id -> Intrinsics
    extrinsic_convention: ExtrinsicConvention
    scale: ScaleStatus
    metres_per_unit: float
    work_dir: Path                          # backend scratch, inside output/reconstructions/<backend>/
    config: Mapping[str, Any]               # resolved `reconstruction:` subtree for this backend
    sparse_model_dir: Path | None = None    # stage-5 COLMAP model (cameras/images/points3D, .bin|.txt)
    seed: int = 0
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if not self.views:
            raise ValueError("ReconstructionInput needs at least one view")
        for expected, view in enumerate(self.views):
            if view.view_id != expected:
                raise ValueError(f"views must be dense 0..N-1: expected {expected}, got {view.view_id}")
            if view.camera_id not in self.cameras:
                raise ValueError(f"view {view.view_id} references unknown camera {view.camera_id}")
            if view.mask_state == MaskState.ABSENT.value:
                raise ValueError(
                    f"view {view.view_id}: ABSENT views must be deactivated by preprocess "
                    "(drop_reason 'no_mask') and never handed to a backend "
                )
        if self.extrinsic_convention != ExtrinsicConvention.WORLD_TO_CAM.value:
            raise NotImplementedError(
                "contract v1 accepts world_to_cam extrinsics only; convert before calling a backend"
            )
        if self.scale != ScaleStatus.METRIC.value and self.metres_per_unit <= 0.0:
            raise ValueError("metres_per_unit must be positive")
        if self.scale == ScaleStatus.METRIC.value and self.metres_per_unit != 1.0:
            raise ValueError("scale=METRIC requires metres_per_unit == 1.0")
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @property
    def num_views(self) -> int:
        return len(self.views)

    def view(self, view_id: int) -> View:
        return self.views[view_id]

    def intrinsics_of(self, view: View) -> Intrinsics:
        return self.cameras[view.camera_id]

    def usable_views(self) -> tuple[View, ...]:
        """Views whose mask is not marked as occluded."""
        return tuple(v for v in self.views if not v.is_occluded())


@dataclass(slots=True)
class ReconstructionStats:
    """Stage numbers. The runner copies these into output/<backend>/stats.json."""

    runtime_s: float = 0.0
    peak_rss_mb: float | None = None
    peak_vram_mb: float | None = None
    num_points: int = 0
    num_vertices: int = 0
    num_faces: int = 0
    texture_count: int = 0
    texture_pixels: int = 0
    backend_iters: int | None = None
    extra: Mapping[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class ReconstructionResult:
    """What a backend returns. Success means at least one usable geometry artefact.

    Artefacts are PRE-isolation: the runner copies ``mesh_path`` to
    ``reconstructions/<backend>/mesh.ply`` and ``export`` never reads that file
    while isolation is enabled (see the module docstring mapping).
    """

    backend: str
    backend_version: str
    success: bool
    stats: ReconstructionStats
    metadata: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    point_cloud_path: Path | None = None     # .ply or COLMAP .bin, pre-isolation
    mesh_path: Path | None = None            # .ply or .obj, pre-isolation
    texture_paths: tuple[Path, ...] = ()     # base-colour maps, same order as materials
    auxiliary_paths: tuple[Path, ...] = ()   # OBJ/MTL, previews, logs: copied, never an export input
    gaussians_path: Path | None = None       # .ply with gaussian attributes, P3 only
    cameras_path: Path | None = None         # refined model, COLMAP text/binary or .json
    contract_version: str = CONTRACT_VERSION

    def validate(self) -> None:
        """Raise ValueError on a contract violation; called by the runner."""
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError(
                f"backend {self.backend} implements contract {self.contract_version}, "
                f"runner speaks {CONTRACT_VERSION}"
            )
        artefacts = [p for p in (self.point_cloud_path, self.mesh_path, self.gaussians_path) if p]
        for path in artefacts + list(self.texture_paths) + list(self.auxiliary_paths):
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"declared artefact missing or empty: {path}")
        if self.success and not artefacts:
            raise ValueError("success=True requires a point cloud, mesh or gaussians file")
        if self.success and self.mesh_path and self.stats.num_faces <= 0:
            raise ValueError("mesh reported with 0 faces")
        for key, value in self.metrics.items():
            if value != value:  # NaN
                raise ValueError(f"metric {key} is NaN")
        for warning in self.warnings:
            if not warning.strip():
                raise ValueError("empty warning string")


class ReconstructionError(RuntimeError):
    """Backend could not produce a usable result; the stage fails with this message."""


class BackendUnavailable(ReconstructionError):
    """Missing binary, weights, GPU or optional dependency; exit code 4."""


@runtime_checkable
class ReconstructionBackend(Protocol):
    """The only interface recon-specialist implements."""

    name: ClassVar[str]
    version: ClassVar[str]
    requires_gpu: ClassVar[bool]
    consumes_masks: ClassVar[bool]

    def is_available(self) -> tuple[bool, str]:
        """(available, human-readable reason) — must not raise, must not be slow."""
        ...

    def run(self, inp: ReconstructionInput) -> ReconstructionResult:
        """Produce the result. May raise ReconstructionError/BackendUnavailable."""
        ...


_REGISTRY: dict[str, type[ReconstructionBackend]] = {}


def register_backend(cls: type[ReconstructionBackend]) -> type[ReconstructionBackend]:
    """Class decorator used by every module in reconstruction/backends/."""
    for required in ("name", "version", "requires_gpu", "consumes_masks"):
        if not hasattr(cls, required):
            raise TypeError(f"{cls.__name__} is missing class attribute {required!r}")
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"backend name {cls.name!r} already registered")
    _REGISTRY[cls.name] = cls
    return cls


def available_backends() -> dict[str, tuple[bool, str]]:
    return {name: cls().is_available() for name, cls in sorted(_REGISTRY.items())}


def get_backend(name: str, config: Mapping[str, Any] | None = None) -> ReconstructionBackend:
    if name not in _REGISTRY:
        raise BackendUnavailable(
            f"unknown reconstruction backend {name!r}; available: {sorted(_REGISTRY)}"
        )
    backend = _REGISTRY[name]()
    ok, reason = backend.is_available()
    if not ok:
        raise BackendUnavailable(f"backend {name!r} unavailable: {reason}")
    return backend
```

### 3.1 What the runner guarantees

`obj3d.reconstruction.runner.build_input(ctx, cfg)` produces the `ReconstructionInput`:

- `image_dir = data/<scene>` — **originals**, never `segmented/`.
- `mask_dir = output/masks` — canonical masks (255 = object); read-only for backends.
- `views` = `index.json` entries with `active == true`, **not in `run.exclude_views`**, **and** a
  `registered` flag in `cameras/camera_models.json`, sorted by `view_id`, renumbered densely 0..N-1.
  Exactly one mask state per view; `ABSENT` views are already inactive (`drop_reason: "no_mask"`) and are
  excluded here as well, and held-out views are excluded by the resolution rule above. The
  original `view_id` is kept in `run.json` (`views[].view_id`) so results can be traced back to
  `index.json`.
- `cameras` = one `Intrinsics` per COLMAP `camera_id`, built **only** from `cameras/camera_models.json`
  (§3.3) — that JSON, not `cameras.bin`, is the camera artefact every backend and every downstream stage
  reads. `K` is in original pixels, `distortion` the remaining parameters in COLMAP order.
- `extrinsic_convention = WORLD_TO_CAM`, `scale`/`metres_per_unit` from `metadata.json` priors
  (default `UNSCALED`, 1.0).
- `config` = `cfg["reconstruction"]` minus other backends' keys.
- `sparse_model_dir` = `output/cameras/sparse/0` when the cameras stage produced a model, else
  `None`. The backend may read it, never modify it; with `None` it must fall back to its own seed
  geometry and record `metadata["sparse_source"]` (contract 1.2.0, request 2026-12-03).
- `work_dir = output/reconstructions/<backend>/work`.
- Post-conditions checked before returning: `len(views) > 0`; every `view.view_id` equals its index;
  every `view.camera_id` exists; no `mask_state == ABSENT`; the union of mask files exists and matches
  `(height, width)`. A violation is a contract error, not a retry.

### 3.2 Convention checklist for backend authors

| Question | Answer |
|---|---|
| `R`, `t` direction | `X_cam = R_wc @ X_world + t_wc` (world-to-camera) |
| Camera axes | OpenCV: +x right, +y down, +z forward |
| Pixel origin | top-left **corner** of the image; pixel centres at `+0.5` |
| `K` layout | `[[fx,0,cx],[0,fy,cy],[0,0,1]]`, `skew = 0`, **original-image pixels** |
| Distortion | `Intrinsics.distortion` in COLMAP order for `model`; empty ⇒ already undistorted |
| Mask dtype/shape | `uint8`, `(height, width)` of the **original**, `255 = object`, `0 = else`  |
| Mask copies | remap + write your own; never overwrite `mask_dir`; record `metadata['mask_undistort']` |
| Mask states you receive | `CLEAN`, `PARTIAL`, `OCCLUDED` only — never `ABSENT`  |
| Units | metres iff `scale == METRIC`; else `metres_per_unit` |
| Up axis | **unknown to backends** — never re-orient; `export` estimates and applies  |
| Multiple cameras | use `view.camera_id`, never assume one camera |
| Missing files | `ValueError`/`ReconstructionError`, never a silent skip |

### 3.3 `cameras/camera_models.json` schema

The single camera artefact consumed by `isolate`, `export`, the runner and every backend. Written by
`obj3d.cameras.models` from the COLMAP model (`cameras.bin`), never hand-edited.

```json
{
  "schema_version": 1,
  "source": {"tool": "colmap", "version": "4.2.1", "model": "sparse/0", "format": "bin"},
  "extrinsic_convention": "world_to_cam",
  "pixel_convention": "corner_origin_centres_at_plus_half",
  "intrinsics_space": "original_pixels",
  "created_at": "2026-12-03T12:00:00Z",
  "colmap_sha256": "…",
  "activity_source": "datasets/viewset.json",
  "views": [
    {
      "view_id": 0,
      "image_id": 1,
      "camera_id": 1,
      "image_name": "IMG_0042.jpg",
      "width": 4032,
      "height": 3024,
      "model": "SIMPLE_RADIAL",
      "K": [[3000.0, 0.0, 2016.0], [0.0, 3000.0, 1512.0], [0.0, 0.0, 1.0]],
      "distortion": [-0.081, 0.002],
      "R_wc": [[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]],
      "t_wc": [0.0, 0.0, 0.0],
      "registered": true,
      "mean_reproj_err_px": 0.0,
      "num_points3d": 0
    }
  ],
  "unregistered": [{"image_name": "IMG_0099.jpg", "view_id": 57, "reason": "no_match"}]
}
```

Normative rules:

- `K` is 3×3, row-major, **original-image pixels** (`width`/`height` are the original sizes). If a
  consumer undidistorts, it derives its own `K'` and records it; this file is never rewritten by a
  consumer.
- `R_wc`, `t_wc` are **world → camera**: `X_cam = R_wc @ X_world + t_wc`, OpenCV axes, so
  `C_world = −R_wcᵀ t_wc`. Storing camera-to-world is a contract violation.
- `distortion` follows the COLMAP parameter order for `model` (`[]` when the model has none).
- `registered: false` rows may appear (with `reason`) so the file is a complete join table.
  Per-view activity is **not stored here** because it changes after `identity-recheck` and the
  `segment --changed-only` repair wave; consumers read `datasets/viewset.json`. A snapshot in
  `camera_models.json` would be stale exactly when it matters.
- `colmap_sha256` hashes `cameras.bin` + `images.bin` so cache invalidation is content-based.

**Contract test (required, §11.3):** `COLMAP model → camera_models.json → ReconstructionInput`, then
assert for every view that `C_world = −R_wcᵀ t_wc` reproduces the COLMAP camera centre within 1e-9, that
`Intrinsics.K` equals the JSON `K` and `width`/`height` equal the original image size, and that a
deliberately transposed `R_wc` fixture is rejected by the test (so the test cannot pass by symmetry).

---

## 4. Alignment invariants (non-negotiable)

The pipeline's most likely silent bug class is a row being dropped in one table but not another. Five
rules prevent it.

1. **`output/datasets/index.json` is the single source of truth for view order.** Created by `ingest`
   with one entry per decodable image, `view_id = 0..N-1` assigned in deterministic sorted-filename
   order. **No stage ever removes or reorders an entry.** Filtering sets `active: false` and appends a
   reason.
2. **Derived tables are keyed by `view_id` or `image_name`, never by array position.** `masks.json`,
   `candidates.json`, `identity.json`, `camera_models.json`, `preprocess.json` all carry `image_name`
   and `view_id`. A join must be explicit; zipping two unordered lists is forbidden.
3. **Masks live in original-image pixel space, canonically**. `masks/<stem>.png` is the *canonical*
   mask: original `width x height`, `uint8`, **255 = object, 0 = everything else**. No stage resizes,
   crops, rotates or overwrites it. A consumer that needs another grid (COLMAP's undistorter, a 1024-px
   network input) writes its own copy and records the remap in
   `ReconstructionResult.metadata["mask_undistort"] = {method, source, size, polarity_verified}`.
   Passing a canonical mask to a consumer that expects undistorted space is a contract violation.
4. **Every geometric transform is recorded, not implied.** If a stage resizes/undistorts an image or a
   mask, it writes the mapping: `preprocess.json` and `index.json.views[i].undistorted` hold the new `K`,
   the scale factor, and a `map_sha256` of the pixel remap; `mask_undistort` holds the mask remap and its
   polarity result. A backend that receives undistorted images gets the *updated* `K`.
5. **The camera set is a subset join, not a new order**. `cameras/camera_models.json` (§3.3) lists
   every processed image with `registered`/`active` flags; `report.json` explains every unregistered one.
   `runner.build_input` intersects `active == true` (index) with `registered == true` (cameras) and
   asserts the result is non-empty and has no duplicate `image_name`.

**Enforcement:** `obj3d.utils.alignment.check_consistency(output_root)` runs at the start of every
stage after `ingest` and asserts (a) `index.json` covers every mask/candidate/identity row,
(b) every `active` view has either a mask row with `mask_state ∈ {clean, partial, occluded}` **or**
`drop_reason: "held_out"`, every `absent` row is inactive with `drop_reason: "no_mask"`, and
every `held_out` row is absent from the resolved `datasets/viewset.json`, (c) histogram shapes
match the original images, (d) no duplicate `image_name`, (e) **when `cameras/camera_models.json`
exists**, every row's `K` has a positive focal length and its `width`/`height` match the original image
. Unit tests call it directly. A failing check is a hard stage failure with exit code 3.

---

## 5. Configuration system

### 5.1 Resolution order

```
configs/default.yaml                 <- all keys, all defaults, always present
  ← configs/profiles/<profile>.yaml  <- machine-sized overrides (deep merge, spec §9 profiles)
  ← configs/local.yaml               <- optional, gitignored, machine paths (colmap.exe, weights dir)
  ← configs/reconstruction/<...>.yaml<- optional, recon-specialist-owned backend tuning
  ← CLI flags                        <- highest precedence, recorded in metadata.json
```

Profiles are named `cpu_light`, `gpu_standard`, `gpu_high` (spec §9). `configs/profiles/ci.yaml` is an
additional profile for tests. Validation: a JSON-Schema in `obj3d/config.py` rejects unknown keys
(typos must fail loudly), every numeric range is checked, and `run.target` must select exactly one of
`prompt`, `category`, `selection`.

`config_hash = sha256(canonical_json(resolved_config_without(paths.*, run.log_level, run.id)))` — the
same value is written into `metadata.json` and every `stats.json`. `run.exclude_views` **is** part of
`config_hash` (two runs with different held-out sets are different runs), but it is only part of the
*stage* keys of the five honouring stages (§7.1), never of `ingest`/`detect`/`identity`/`cameras`.

#### Held-out exclusion  — normative

The benchmark hands the pipeline a held-out set (`benchmarks/PROTOCOL.md` §3.1–§3.3) and then *verifies*
that the object in those views never reached the reconstruction. The pipeline contract, coordinated with
`benchmarks/lib/leak.py` and `benchmarks/run.py`:

1. **Inputs and unit.** `run.exclude_views` (YAML list), `run.views_file` (YAML path, optional) and
   `--views-file` (CLI, overrides the YAML path but is still unioned with `run.exclude_views`) all
   contain **`image_name` values** — basenames exactly as in `index.json`, e.g. `IMG_0042.jpg`. The CLI
   merges config + file into one sorted, de-duplicated list, records `views_file_sha256` when a file was
   used, and **rejects any name absent from `index.json`** (exit 2): a typo would otherwise silently
   un-hold-out a view.
   *Rationale for names instead of `view_id`:* the views-file, the split fingerprint and
   `run_manifest.json.views.excluded` are all keyed by basename; an integer id would need a second join
   and would break as soon as two directories contain the same filename (which `ingest` rejects anyway).
2. **`cameras` ignores the list.** It registers **every** image in `index.json`, held-out included, and
   its `views_used` must contain the held-out names. For a view with no canonical mask (held-out or
   `ABSENT`), the camera-stage *consumer copy* is an all-255 "keep everything" mask: only that view's
   pixels enter SfM, no object information, which PROTOCOL §3.2 explicitly allows.
3. **The five honouring stages** — `segment`, `preprocess`, `reconstruct`, `isolate`, `export` — resolve
   `effective_views = [v for v in index.views if v.active and v.image_name not in exclude]`, write
   `datasets/viewset.json` (see 5), and **never open an excluded view's image or mask**. In
   `masks.json` those rows carry `drop_reason: "held_out"`, `mask_path: null`, `mask_state: null`
   (interaction, §2.3). `index.json` is **not** modified: exclusion is a property of the downstream
   view set, not of the camera set.
4. **One resolved set, asserted everywhere.** Every honouring stage re-resolves the list from config and
   asserts that `datasets/viewset.json` matches (`sha256` of the resolved names); on mismatch it rewrites
   the file before doing any work. A stale view set can therefore never outlive a config change, even for
   `obj3d run --from preprocess` after editing `exclude_views`.
5. **Effective per-view usage output — what the leak check reads.** After every stage (idempotent), the
   runner writes `output/run_manifest.json`:

   ```json
   {
     "schema_version": 1,
     "run_id": "dtu__scan_a__pg_masked__cpu_standard",
     "config_hash": "sha256:…",
     "views": {"total": 50, "active": 45, "excluded": ["IMG_0007.jpg", "IMG_0015.jpg"]},
     "stages": {
       "cameras":    {"views_used": ["…all 50, held-out included…"], "views_excluded": []},
       "segment":    {"views_used": ["…45…"], "views_excluded": ["IMG_0007.jpg", "IMG_0015.jpg"]},
       "preprocess": {"views_used": ["…"], "views_excluded": ["…"]},
       "reconstruct":{"views_used": ["…"], "views_excluded": ["…"]},
       "isolate":    {"views_used": ["…"], "views_excluded": ["…"]},
       "export":     {"views_used": ["…"], "views_excluded": ["…"]}
     }
   }
   ```

   and every stage's `stats.json` additionally carries `views_used` and `views_excluded` (same
   semantics), which is the harness's fallback when `run_manifest.json` is missing. `views_used` means
   "views whose pixels contributed to this stage's output", so `detect`/`identity` may legitimately list
   all views while `segment` onward must not list a held-out one. Stage keys are exactly `cameras`,
   `segment`, `preprocess`, `reconstruct`, `isolate`, `export`.
6. **Cache.** The resolved exclusion list is a component of the input signature of the five honouring
   stages **only** (§7.1). Toggling the held-out set therefore never re-runs `ingest`, `detect`,
   `identity` or `cameras` — SfM is shared infrastructure and must not be recomputed per split.
7. **Failure modes.** Unknown image name → exit 2. Excluding every view → `preprocess` fails with the
   per-reason counts (`< min_views`). A held-out view appearing in `views_used` of a honouring stage is a
   contract violation and fails `check_consistency` before export.

### 5.2 `configs/default.yaml` (Phase 1 target)

```yaml
run:
  dataset: null            # data/<scene>; also settable with --data
  id: null                 # benchmark run id; copied into output/run_manifest.json
  exclude_views: []        # held-out image NAMES (basename); see "Held-out exclusion" below
  views_file: null         # optional file with one image name per line; union with exclude_views
  target:
    prompt: null           # "red car"
    category: null         # "car" (COCO/Vocabulary class, or YOLOE text)
    selection: null        # {"image": "...", "box": [x0,y0,x1,y1]} or {"image": "...", "point": [x,y]}
  seed: 0
  threads: 6               # 4C/8T: leave 2 for OS + GPU driver
  device: auto             # auto|cuda|cpu
  log_level: INFO
  keep_intermediate: true

paths:
  output: output
  weights: weights
  scratch: null            # optional SSD scratch, only after measuring on the target machine

ingest:
  formats: [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"]
  apply_exif_orientation: true
  read_focal_prior: true
  duplicate_phash_threshold: 6        # hamming distance, 64-bit pHash
  blur_laplacian_min: 60.0            # variance of Laplacian on a 1024 long side
  min_short_side: 640
  max_images: 120
  exposure_clip_fraction_max: 0.10

detect:
  backend: grounding_dino             # grounding_dino|yoloe|yolo|manual
  box_threshold: 0.25
  text_threshold: 0.25
  max_image_size: 1024                # detector input; boxes are rescaled to ORIGINAL pixels
  max_candidates_per_image: 20
  batch_size: 1
  amp: true
  models:
    grounding_dino: IDEA-Research/grounding-dino-tiny
    yoloe: yoloe-11s-seg.pt

identity:
  embedder: dinov2_small              # dinov2_small|dinov2_base|clip_b32|none
  embed_size: 518
  appearance_weight: 0.6              # rest is the local-feature score
  local_feature: sift                 # sift|none  (superpoint optional extra)
  min_local_inliers: 25
  min_appearance_similarity: 0.55
  ambiguous_margin: 0.08
  require_confirmation: true
  min_views_for_accept: 3
  recheck:                            # stage 7, post-SfM
    enabled: true
    min_track_overlap: 3              # shared 3D tracks with the confirmed seed
    min_mask_agreement: 0.5           # fraction of candidate 3D points inside the mask
    rerun_segment_on_change: true      # only for views whose decision changed

segment:
  backend: sam2                       # sam2|sam2_ultralytics|mobilesam|box
  models:
    sam2: facebook/sam2.1-hiera-small
    mobilesam: mobile_sam.pt
  points_per_side: 16
  stability_score_min: 0.90
  area_vs_box: [0.35, 1.15]           # mask pixels vs ORIGINAL-pixel box area
  min_mask_pixels: 2000
  empty_mask_state: absent            # empty/failed mask -> MaskState.ABSENT
  temporal_iou_min: 0.45
  dilate_for_sfm_px: 12
  previews: true

preprocess:
  min_views: 8
  max_views: 60
  drop_mask_states: [occluded]        # absent is always dropped (drop_reason "no_mask")
  mask_area_ratio: [0.005, 0.85]
  dedupe_view_iou: 0.90
  coverage_sectors: 8
  undistort: false                    # ONLY valid for backends that remap masks themselves ;
                                      #   the COLMAP backend undistorts canonically + per consumer
  undistort_max_size: 2000

cameras:
  tool: colmap
  binaries:
    colmap: null                      # configs/local.yaml or PATH; doctor resolves
  matcher: exhaustive                 # exhaustive|sequential|vocab_tree|spatial
  feature:
    max_image_size: 2000
    use_gpu: true
    domain_size_pooling: true
  mask_mode: object_only              # object_only|full_frame
  mask:
    path_style: png_named_by_image    # one PNG per image, basename identical to the image
    polarity: verify                  # verify|normal|inverted - from `colmap ... -h` + smoke test
  mapper:
    ba_refine_focal_length: true
    ba_refine_principal_point: false
    ba_refine_extra_params: false
    min_num_matches: 15
    init_min_tri_angle: 4.0
  min_registered_fraction: 0.6
  max_mean_reprojection_error_px: 1.5
  fallback_full_frame: true

reconstruction:
  backend: photogrammetry
  dense:
    enabled: true
    tool: colmap_patchmatch
    max_image_size: 1600
    geom_consistency: true
    window_radius: 5
    num_samples: 15
    fusion:
      min_num_pixels: 3
      check_num_images: 40
      max_image_size: 1600
      mask_path: work/dense/masks_undistorted   # consumer copy in UNDISTORTED space
      mask_polarity: verify
      mask_smoke_test: true            # hard gate: fused points inside the object mask
  mesh:
    method: poisson                   # poisson|delaunay
    poisson_depth: 9
    poisson_trim: 8.0
    delaunay_max_proj_dist: 2.0
    simplify_target_faces: 150000
  texture:
    enabled: true
    max_texture_size: 2048
    min_resolution: 512
  cleanup:
    min_component_faces: 500          # backend-side pre-trim; isolate owns the final decision
  seed: 0

isolate:                              # visibility first, mask vote second, geometry last
  enabled: true
  visibility:
    source: dense_depth               # dense_depth|mesh_zbuffer|none
                                      #   mesh_zbuffer = z-buffer of a PROVISIONAL mesh built from the
                                      #   unfiltered cloud (isolate/remesh.py), never the final mesh
    depth_tolerance_rel: 0.02         # "is this the nearest surface" in relative depth
    min_views: 2                      # must be nearest in >= k views
  mask_vote:
    min_views: 2
    min_inlier_views_ratio: 0.5
  plane:
    enabled: true
    ransac_threshold_rel: 0.01        # relative to the cloud bounding-box diagonal
    min_inlier_ratio: 0.15
  components:
    largest_only: true
    keep_components_touching_object: true
    min_component_faces: 500
  remesh_point_clouds: true           # point-only backends get meshed here, not in the backend
  min_points: 500

export:
  formats: [glb, obj, ply]
  center_at_origin: true
  up_axis: y                          # OUTPUT axis, applied only if up_confidence >= up_confidence_min
  up_estimate:                        # estimate the output up axis
    enabled: true
    source: sparse_cloud              # sparse_cloud|mesh
    method: ransac_plane
    ransac_threshold_rel: 0.01
    min_inlier_ratio: 0.15
  up_confidence_min: 0.6
  apply_scale: auto                   # auto|none|metres
  texture_format: png
  embed_textures: true
  preview: true
  preview_size: 1024

cache:
  mode: content                       # content|mtime|off
  hash_algorithm: sha256
  store: output/.cache
```

### 5.3 Profiles sized for this machine

Only overrides are listed; unlisted keys inherit `default.yaml`.

**`configs/profiles/cpu_light.yaml`** — 4C/8T, ≤8 GB RAM, no usable GPU (also the CI-ish profile):

```yaml
run: {threads: 4, device: cpu}
detect: {max_image_size: 768, batch_size: 1, amp: false}
identity: {embedder: dinov2_small, local_feature: sift, embed_size: 392, recheck: {enabled: true}}
segment: {backend: mobilesam, points_per_side: 12}
preprocess: {max_views: 40, undistort: true}     # no COLMAP dense → this backend needs its own remap
cameras:
  feature: {max_image_size: 1600, use_gpu: false}
  matcher: sequential
reconstruction:
  dense: {enabled: false}             # no CUDA → sparse + Delaunay, NO dense texture
  mesh: {method: delaunay, simplify_target_faces: 80000}
  texture: {max_texture_size: 1024}
isolate:
  visibility: {source: mesh_zbuffer}  # no dense depth available; z-buffer the Delaunay mesh
export: {preview: false}
```

**`configs/profiles/gpu_standard.yaml`** — **this machine** (GTX 1650 SUPER 4 GB, 15.8 GB RAM):

```yaml
run: {threads: 6, device: cuda}
detect: {max_image_size: 1024, batch_size: 1, amp: true}
identity: {embedder: dinov2_small, embed_size: 518, local_feature: sift,
           recheck: {enabled: true, min_track_overlap: 3}}
segment: {backend: sam2, points_per_side: 16}
preprocess: {max_views: 60, undistort: false}   # photogrammetry backend does its own remap
cameras:
  feature: {max_image_size: 2000, use_gpu: true}
  matcher: exhaustive                 # ≤60 views: 1770 pairs, fine
reconstruction:
  dense: {enabled: true, max_image_size: 1600,
          fusion: {max_image_size: 1600, check_num_images: 40, mask_smoke_test: true}}
  mesh: {method: poisson, poisson_depth: 9, simplify_target_faces: 150000}
  texture: {max_texture_size: 2048}
isolate:
  visibility: {source: dense_depth}   # patch_match_stereo depth maps exist here
```

**`configs/profiles/gpu_high.yaml`** — ≥16 GB VRAM, ≥32 GB RAM (not this machine; future proof):

```yaml
run: {threads: 12, device: cuda}
detect: {max_image_size: 1536, batch_size: 4}
identity: {embedder: dinov2_base, local_feature: superpoint}
segment: {backend: sam2, models: {sam2: facebook/sam2.1-hiera-base-plus}, points_per_side: 32}
preprocess: {max_views: 120}
cameras: {feature: {max_image_size: 3200}, matcher: vocab_tree}
reconstruction:
  dense: {enabled: true, max_image_size: 2400}
  mesh: {method: poisson, poisson_depth: 11, simplify_target_faces: 500000}
  texture: {max_texture_size: 4096}
```

**`configs/profiles/ci.yaml`** — tests only, no network, no GPU:

```yaml
run: {threads: 2, device: cpu, log_level: WARNING, keep_intermediate: false}
ingest: {max_images: 16, blur_laplacian_min: 0}
detect: {backend: manual}            # boxes come from the fixture (original pixels)
identity: {embedder: none, local_feature: sift, require_confirmation: false,
           recheck: {enabled: true, min_track_overlap: 2}}   # stage 7 is exercised
segment: {backend: box}              # fixture masks exist; box backend for the smoke path
preprocess: {max_views: 16, min_views: 6, undistort: true}   # CI backend has no dense workspace
cameras: {feature: {max_image_size: 800, use_gpu: false}, matcher: exhaustive,
          min_registered_fraction: 0.5}
reconstruction: {dense: {enabled: false}, mesh: {method: delaunay, simplify_target_faces: 5000},
                 texture: {max_texture_size: 512}}
isolate: {visibility: {source: mesh_zbuffer}, min_points: 50}   # no dense depth in CI
export: {preview: false}
cache: {mode: content}
```

---

## 6. CLI

Single entry point `obj3d` (Typer). Every stage is a command; `run` chains them.

```text
obj3d doctor [--json]                                   # environment report -> output/doctor.json
obj3d ingest      --config configs/default.yaml --profile gpu_standard --data data/street1
obj3d select      --image IMG_0042.jpg --box 812,340,1460,1010        # ORIGINAL pixels
obj3d select      --image IMG_0042.jpg --point 1130,700 --grow 120
obj3d detect      --prompt "red car" | --category car | --selection detections/selection.json
obj3d identity    [--confirm]                           # --confirm: interactive accept/reject of ambiguous
obj3d segment     [--changed-only]                      # --changed-only: the  repair wave after recheck
obj3d preprocess
obj3d cameras
obj3d identity-recheck                                  # stage id: identity_recheck
obj3d reconstruct [--backend photogrammetry|gaussian|ai]
obj3d isolate
obj3d export

obj3d run --data data/street1 --prompt "red car"        # ingest..export
obj3d run --data data/street1 --prompt "red car" --views-file heldout.txt --run-id bench_dtu_a
obj3d run --from segment --to export                    # resume a chain
obj3d run --force cameras --force reconstruct           # repeatable; also --force all
obj3d status [--json]                                   # per-stage cache state + last stats
obj3d cache list | cache clear [--stage masks]
```

Global flags: `--config PATH` (repeatable), `--profile NAME`, `--data PATH`, `--output PATH`,
`--prompt/--category/--selection`, `--views-file PATH` (held-out image names), `--run-id ID`,
`--device auto|cuda|cpu`, `--threads N`, `--seed N`, `--force STAGE` (repeatable, alias of
`--force all`), `--dry-run`, `--json`, `-v/-q`.

Non-negotiable behaviours:

- **`detect`, `identity`, `segment`, `preprocess` and `cameras` never import
  `obj3d.reconstruction`** (nor torch beyond what detection/segmentation needs). Enforced by a unit
  test that asserts `sys.modules` after the stage. Users can stop after masks and inspect them.
- `select --box` **rejects** a box with `x1 > image_width`, `y1 > image_height` or `x1 <= x0`
  (exit 2) instead of clipping silently — boxes are original pixels and must stay inside.
- `--force <stage>` reruns exactly that stage and everything downstream *only if* downstream cache keys
  change (they usually do). `--force cameras` also deletes `cameras/sparse` to avoid stale models.
  `--force identity_recheck` additionally re-runs `segment` **only** for views whose decision changed
then everything downstream.
- `export` refuses to run (exit 3) when `isolate.enabled` and the resolved geometry input is not
  `isolated_mesh.ply`.
- `--views-file` is merged with `run.exclude_views` (union, sorted); an entry that is not an
  `index.json` image name is a **config error (exit 2)**, never a silent no-op. `--run-id` only names
  the run (`run_manifest.json.run_id`, benchmark record) and is excluded from `config_hash`.
- Every command prints the cache key it computed and whether it hit or missed.
- Exit codes: `0` ok · `2` usage/config error · `3` stage failed · `4` environment/`doctor` failure
  (missing COLMAP, weights, CUDA) · `5` needs user confirmation (ambiguous identity, no target found).

---

## 7. Caching and resume

### 7.1 Cache key

```
stage_key(stage) = sha256( canonical_json({
    "schema": STAGE_SCHEMA_VERSION[stage],
    "stage": stage,
    "config": resolved_config_subtree(stage),          # excluding paths.*, run.log_level
    "upstream": [stage_key(s) for s in DIRECT_DEPENDENCIES[stage]],
    "inputs": input_signature(stage),                  # see below
    "tool_versions": tool_versions(stage),             # colmap exe version, torch, model sha256
}))
```

`input_signature` is content-based, never mtime-based:

| Stage | Signature content |
|---|---|
| ingest | sorted list of `(relpath, size)` of `data/<scene>/**` (content is hashed *into* the manifest) |
| detect | `sha256` of `datasets/index.json` + `sha256` of `detections/selection.json` (if used) |
| identity | `sha256` of `detections/candidates.json` |
| segment | `sha256` of `detections/identity.json` |
| preprocess | `sha256` of `datasets/index.json` + `sha256` of `masks/masks.json` |
| cameras | `sha256` of `cameras`-relevant slice of `index.json` + `sha256` of `datasets/preprocess.json` |
| identity_recheck | `sha256` of `detections/identity.json` + `sha256` of `cameras/camera_models.json` + `sha256` of `cameras/sparse/0/points3D.bin`  |
| reconstruct | `sha256` of `cameras/camera_models.json` + `sha256` of `masks/masks.json` + `sha256` of the rechecked `detections/identity.json` |
| isolate | `sha256` of the backend's `points.ply`/`mesh.ply` + `sha256` of the depth maps when `visibility.source: dense_depth`  |
| export | `sha256` of `reconstructions/<backend>/isolated_mesh.ply` when `isolate.enabled`, else of `mesh.ply`  |

`DIRECT_DEPENDENCIES`: `reconstruct` depends on **`identity_recheck`** (so a changed accepted view set
invalidates the masks it consumed and everything downstream), and `export` depends on `isolate` when it
is enabled. When `identity.recheck.enabled: false`, `identity_recheck` is `skipped` with a record and
`reconstruct` depends on `identity` instead — the dependency edge is recorded in `_stage.json`, not
inferred from timestamps.

**Held-out exclusion component.** The resolved, sorted exclusion list is appended to
`input_signature` — as `"exclude_views": [<image names>]` plus `views_file_sha256` when a views-file was
used — of **exactly** these stages:

| Stage | exclusion list in its key? | Why |
|---|---|---|
| `ingest`, `detect`, `identity` | **no** | they index/score every image; the held-out set does not change their output |
| `cameras` | **no** | SfM is shared infrastructure and must never be recomputed per split (PROTOCOL §3.2) |
| `segment`, `preprocess`, `reconstruct`, `isolate`, `export` | **yes** | each must change when a view leaves the downstream set |

Mechanical consequence, asserted in §11.3: changing only `run.exclude_views` leaves `cameras`
`status: skipped` and re-runs `segment` → `export`.

Image content hashes are computed once by `ingest` (`sha256`, streamed, ~1 s per 100 MB) and reused by
every later stage; per-item caches (boxes, embeddings, masks) are keyed by
`(image_sha256, param_hash)` so a partially re-run stage only recomputes what changed.

### 7.2 Records and invalidation

- `output/.cache/stage_hashes.json` — append-only map `stage -> {key, config_hash, upstream[], at,
  outputs[], status}`.
- `output/<stage>/_stage.json` — the same record next to the artefacts (self-contained, survives a
  cache wipe of `.cache`).
- `output/datasets/viewset.json` — the resolved downstream view set (per-view `excluded` /
  `drop_reason`, `views_file_sha256`, `counts`); rewritten only when the resolved list changes, and
  re-asserted by every honouring stage.
- `output/run_manifest.json` — effective per-view usage per stage, refreshed after every stage, for the
  benchmark leak check (§5.2 item 5).
- A stage is **skipped** iff the key matches **and** every declared output exists and is non-empty.
  Otherwise it runs (`reason=cache_miss|output_missing|forced`).
- What invalidates: any change to the stage's config subtree, any upstream key change, a different
  COLMAP/model version, or `--force`. Editing a comment in YAML does not (canonical JSON).
- **Resume**:
  - `ingest` — skips already-hashed images.
  - `detect`/`segment`/`identity` — per-image caches; an interrupted run resumes where it stopped.
  - `cameras` — reuses `cameras/colmap.db` (features/matches) and only re-runs the mapper.
  - `identity_recheck` — pure function of tracks + masks; re-runs in seconds, never re-runs SfM. A changed
    decision marks only the affected views' `segment` entries stale (per-image cache keys).
  - `reconstruct` — the backend may checkpoint into `work/`; the runner refuses to start if
    `run.json` says `completed` unless forced.
  - `isolate` — recomputes from the backend cloud; safe to force at any time, including after export
     because export's key depends on `isolated_mesh.ply`.
  - `export` — writes to `final/.tmp-<pid>/` then atomically renames; a crash never leaves a
    half-written `object.glb`.

---

## 8. Logging and profiling

### 8.1 Structured logs

One JSONL file per run: `output/logs/run-<UTC ISO>-<pid>.jsonl`, one object per line:

```json
{"ts":"2026-12-03T12:00:01.234Z","level":"INFO","stage":"cameras","event":"colmap.match.done",
 "view_id":null,"image":"IMG_0042.jpg","duration_ms":1830,"msg":"matched 1770 pairs","extra":{}}
```

Required fields: `ts`, `level`, `stage`, `event`, `msg`. Optional: `duration_ms`, `view_id`, `image`,
`count`, `extra`. Exceptions log `level=ERROR`, `event=<stage>.failed`, `exc_type`, `exc_msg`,
`traceback` (truncated to 8 KB). Console output is a human-readable projection of the same events.
`--json` makes stdout pure JSONL for machine consumption.

### 8.2 `stats.json` (every stage)

```json
{
  "schema_version": 1,
  "stage": "cameras",
  "run_id": "dtu__scan_a__pg_masked__cpu_standard",
  "status": "ok",
  "started_at": "2026-12-03T11:58:00Z",
  "finished_at": "2026-12-03T12:04:11Z",
  "runtime_s": 371.4,
  "peak_rss_mb": 5123.4,
  "peak_vram_mb": 3120.0,
  "peak_cpu_pct": 78.2,
  "peak_gpu_util_pct": 91.0,
  "gpu": {"name": "NVIDIA GeForce GTX 1650 SUPER", "total_mb": 4096,
          "sampler": "nvidia-smi", "interval_s": 0.5},
  "counters": {"n_input": 50, "n_registered": 44, "registered_fraction": 0.88},
  "views_used": ["IMG_0001.jpg", "…"],
  "views_excluded": ["IMG_0007.jpg"],
  "cache_key": "sha256:…",
  "skipped": false,
  "config_hash": "sha256:…",
  "versions": {"python": "3.12.10", "obj3d": "0.1.0", "colmap": "4.2.1"},
  "errors": []
}
```

`views_used` / `views_excluded` are image names and are read by the benchmark's leak check when
`run_manifest.json` is absent (§5.2 item 5). For `cameras`, `views_used` includes held-out views;
for the honouring stages it must not.

### 8.3 Sampling and cleanup

- `obj3d.profiling.Meter` starts one daemon thread at stage start, samples every 500 ms:
  - RSS/CPU via `psutil.Process().memory_info().rss` / `cpu_percent()`;
  - VRAM: `torch.cuda.memory_allocated()`/`max_memory_allocated()` when torch is imported, else
    `nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits` via
    `subprocess` (the documented fallback, because COLMAP is a subprocess and torch may be absent);
  - GPU utilisation from the same `nvidia-smi` call.
- Cold-start VRAM is captured before the stage so the reported peak is the stage's own growth where
  possible; `nvidia-smi` totals include the desktop (~380 MB) — this is recorded in the `gpu` block.
- `ctx.free_gpu()` runs at stage end **and** between models inside a stage:
  `del model; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()`.
- Every stage records the sampler used, so a benchmark can tell a real VRAM peak from a sampled one.

---

## 9. Dependency tiers

Installed as extras: `pip install -e "."`, `".[gpu]"`, `".[ai]"`, `".[gaussian]"`, `".[dev]"`.
`base` alone must run `ingest → cameras → reconstruct(sparse/Delaunay) → export` on CPU.

### 9.1 `base` — mandatory, CPU-only capable

| Package | Version pin | Size (wheel) | Licence | Why |
|---|---|---|---|---|
| `numpy` | `>=2.1,<3` | ~19 MB | BSD-3 | arrays everywhere |
| `scipy` | `>=1.14,<2` | ~45 MB | BSD-3 | linear algebra, Delaunay, KD-trees |
| `pillow` | `>=11,<14` | ~2.6 MB | HPND | image I/O, EXIF |
| `opencv-python` | `>=4.10` (abi3) | ~40 MB | Apache-2.0 (OpenCV), MIT wrapper | Laplacian blur, SIFT, resizing, undistort |
| `scikit-image` | `>=0.24` | ~13 MB | BSD-3 | SSIM, region props, morphology |
| `pyyaml` | `>=6` | ~0.15 MB | MIT | config |
| `jsonschema` | `>=4.20` | ~0.1 MB | MIT | config validation |
| `psutil` | `>=6` | ~0.5 MB | BSD-3 | RSS/CPU profiling |
| `trimesh` | `>=4.5` | ~0.7 MB (pure) | MIT | mesh I/O, GLB/OBJ export, validation |
| `pycolmap` | `==4.2.1` | ~7 MB `[ESTIMATE]` | new BSD | read/write COLMAP models (matches COLMAP 4.2.1) |
| `imagehash` | `>=4.3` | ~0.02 MB | BSD-2 | pHash duplicates |
| `natsort` | `>=8` | ~0.02 MB | MIT | deterministic filename ordering |
| `typer` + `rich` | `>=0.12` / `>=13` | ~1.2 MB | MIT | CLI + console output |
| `tqdm` | `>=4.66` | ~0.08 MB | MPL-2.0/MIT | progress |

Total ≈ **130 MB** download, ≈ 400 MB installed `[ESTIMATE]`.

### 9.2 `[gpu]` — CUDA PyTorch (accelerator for `[ai]` and `[gaussian]`)

| Package | Version pin | Size (wheel) | Licence |
|---|---|---|---|
| `torch` | `2.9.1+cu126` (what the cu126 index served on 2026-12-03; `requirements-lock.txt` is authoritative) | **2464.8 MB** (verified) | BSD-3 |
| `torchvision` | `0.24.1+cu126` (same index) | **8.8 MB** (installed 2026-12-04) | BSD-3 |

> **Pin correction (iteration 1b, developer).** `torchvision 0.29.1+cu126` **requires `torch>=2.14.0`**,
> so it cannot be paired with `torch==2.9.1`: pip reports *"Cannot install torch==2.9.1 and
> torchvision==0.29.1+cu126 because these package versions have conflicting dependencies"*. The cu126
> index resolves the compatible pair to **torchvision 0.24.1+cu126**, which is what is installed and
> verified (`torch.cuda.is_available() == True`). `requirements-lock.txt` (`pip freeze`) is authoritative.

CPU-only installs use `torch==2.9.1` from PyPI (120.9 MB, verified) and still satisfy the extra.
Installed footprint ≈ 5–6 GB `[ESTIMATE]` (CUDA DLLs unpack large).

### 9.3 `[ai]` — detection, segmentation, embeddings

| Package | Version pin | Size | Licence | Notes |
|---|---|---|---|---|
| `transformers` | `>=4.46` | ~10 MB (pure) | Apache-2.0 | Grounding DINO, DINOv2, OWLv2 |
| `timm` | `>=1.0` | ~2 MB (pure) | Apache-2.0 | DINOv2 backbones |
| `sam2` | `@ git+https://github.com/facebookresearch/sam2` (no wheel) | ~1 MB | Apache-2.0 | SAM 2.1 (`sam2.1-hiera-small`) |
| `ultralytics` | `>=8.3` | ~1.2 MB code + ~200 MB deps (pandas, matplotlib, opencv) | **AGPL-3.0** | optional: YOLO/YOLOE/FastSAM/MobileSAM loaders |
| `open-clip-torch` | optional | ~1 MB | MIT | only if CLIP embeddings are wanted |

### 9.4 `[gaussian]` — P3, needs a CUDA toolkit to build

| Package | Version | Licence | Notes |
|---|---|---|---|
| `gsplat` | `==1.5.3` | Apache-2.0 | **sdist only on Windows** (no win_amd64 wheel) → requires CUDA toolkit + MSVC; `UNVERIFIED` on this machine |
| `plyfile` | `>=1.0` | GPL-3.0 `(repo)` | Gaussian PLY I/O |
| `fused-ssim` | `>=0.1` | MIT | training loss |
| `nerfview` | optional | Apache-2.0 | viewer |

Reference implementation `graphdeco-inria/gaussian-splatting` is **non-commercial** research code; the
thesis implementation must be audited before reuse (see the separate thesis audit).

### 9.5 `[dev]`

`pytest>=8`, `pytest-cov`, `pytest-timeout`, `ruff`, `mypy`, `pre-commit`, `hypothesis`.

### 9.6 What P1 actually needs

`base` + `[gpu]` (or CPU torch) + `[ai]` + COLMAP 4.2.1 binary. `[gaussian]` is **not** required for
P1 and `[ai]` must degrade: with no torch installed, `segment.backend: box` and
`detect.backend: manual` still let a user run ingest → masks(from boxes) → cameras → reconstruct →
export.

---

## 10. Windows install plan

Every step is copy-pasteable in PowerShell. Sizes are the measured reference-workstation figures. `> 1 GB` flagged,
`> 5 GB` marked **needs user approval** (nothing in P1 qualifies).

Paths below are relative to the repository root; replace `<repo>` with your own checkout.

### 10.1 Step 0 — pre-flight

```powershell
cd <repo>
python --version                      # expect 3.15.1 today; it is NOT the venv interpreter
nvidia-smi                            # driver 621.01, 4096 MiB
Get-PSDrive C,D | Select-Object Name,@{n='FreeGB';e={[math]::Round($_.Free/1GB,1)}}
```

### 10.2 Step 1 — Python 3.12 venv (download 25.7 MB)

```powershell
winget install --id Python.Python.3.12 -e --scope user
# or: https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe  (25.7 MB, PSF licence)
py -3.12 -m venv .venv                   # ~50 MB now, ~8-10 GB after torch
.\.venv\Scripts\python -m pip install --upgrade pip wheel
```

Keeping the venv on a fast disk makes imports and torch DLL loads noticeably faster. The
examples below use `.venv` in the repository root; adjust the paths if you keep it elsewhere.
`pyproject.toml` pins `requires-python = ">=3.12,<3.14"`.

### 10.3 Step 2 — Python dependencies (~2.9 GB download, `[gpu]` dominates)

```powershell
.\.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip check
.\.venv\Scripts\pip freeze > requirements-lock.txt
.\.venv\Scripts\pip install -e ".[ai]"
.\.venv\Scripts\pip install sam2 @ git+https://github.com/facebookresearch/sam2.git
.\.venv\Scripts\pip install -e ".[dev]"
.\.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Let the index choose the pair (at the time of writing it serves `torch 2.9.1+cu126` and
`torchvision 0.24.1+cu126` for cp312/cp313 — the compat pair for torch 2.9.1; `torchvision 0.29.x`
requires `torch>=2.14` and is rejected by pip — and the index owner guarantees the compatibility, not
this document). `requirements-lock.txt` is the pin that matters and is what `metadata.json` records.

Expected: `2.9.1+cu126 True NVIDIA GeForce GTX 1650 SUPER`. If `False`, the wheel is CPU-only or the
driver is too old — do not proceed to GPU stages.

### 10.4 Step 3 - COLMAP 4.2.1 (download 395.5 MB)

Binaries live in **`tools/`** (gitignored), not `third_party/`. `obj3d doctor` searches
`cameras.binaries.colmap` → `tools/colmap/**/colmap.exe` → `PATH`, so either location works.

```powershell
New-Item -ItemType Directory -Force tools\colmap | Out-Null
Invoke-WebRequest -Uri https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip `
    -OutFile tools\colmap\colmap-4.2.1-cuda.zip
Expand-Archive tools\colmap\colmap-4.2.1-cuda.zip -DestinationPath tools\colmap -Force
Get-ChildItem -Recurse tools\colmap -Filter colmap.exe | Select-Object FullName
& (Get-ChildItem -Recurse tools\colmap -Filter colmap.exe | Select-Object -First 1).FullName -h
```

Then in `configs/local.yaml` (gitignored):

```yaml
cameras:
  binaries:
    colmap: tools/colmap/bin/colmap.exe
paths:
  weights: weights
```

Fallback if the CUDA build fails to start (`cudart64_*.dll` missing): use
`colmap-x64-windows-nocuda.zip` (121.8 MB) and set `reconstruction.dense.enabled: false` — P1 still
completes via sparse + Delaunay, at lower quality. Installing the CUDA toolkit (~3–4 GB,
`[ESTIMATE]`, not downloaded) is a **separate decision** that needs the orchestrator's approval.

### 10.5 Step 4 — weights (download 917 MB, ~955 MB with the CPU-only extras)

```powershell
.\.venv\Scripts\python scripts\fetch_weights.py --set p1 --dest weights --yes
# downloads, prints name+size+sha256 before writing, refuses to run without --yes
#   IDEA-Research/grounding-dino-tiny  657 MB  Apache-2.0
#   facebook/sam2.1-hiera-small        176 MB  Apache-2.0
#   facebook/dinov2-small               84 MB  Apache-2.0
```

`--set all` would add OWLv2 (591 MB), SAM 2.1 base+ (308 MB), CLIP (577 MB), DepthAnything-V2-Small
(95 MB) — still under 5 GB. `--set p4` (Hunyuan3D-2.1, ~13 GB) **needs user approval** and is not part
of any default profile.

### 10.6 Step 5 — optional: ffmpeg (113.9 MB), OpenMVS (21.3 MB), CUDA toolkit (~3–4 GB)

```powershell
# ffmpeg: only to turn video into frames
Invoke-WebRequest https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip -OutFile third_party\ffmpeg.zip
Expand-Archive third_party\ffmpeg.zip -DestinationPath third_party\ffmpeg -Force

# OpenMVS: fallback texturer only; AGPL-3.0; needs VC++ redist
Invoke-WebRequest https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Windows_x64.zip `
    -OutFile third_party\openmvs.zip

# CUDA toolkit: ONLY if we build gsplat / use OpenMVS CUDA (needs orchestrator approval)
# https://developer.nvidia.com/cuda-downloads  (~3-4 GB [ESTIMATE])
```

### 10.7 Step 6 — `obj3d doctor`

`obj3d doctor` writes `output/doctor.json` and exits 4 on a blocking problem. Checks:

| Check | Pass condition | Blocking |
|---|---|---|
| Python | `3.12.x`, 64-bit, venv path reported | yes |
| Base imports | numpy, scipy, cv2, PIL, trimesh, pycolmap, psutil, yaml | yes |
| Torch | importable, `torch.cuda.is_available()`, device name, total VRAM ≥ 3800 MB | for `detect`/`segment` |
| `pycolmap` vs `colmap.exe` | major.minor equal (4.2) | warn |
| `colmap.exe` | exists, `colmap -h` lists `patch_match_stereo`, `stereo_fusion`, `mesh_texturer`, `delaunay_mesher` | yes for `cameras` |
| COLMAP mask support  | `colmap feature_extractor -h` lists `--ImageReader.mask_path`; `colmap stereo_fusion -h` lists its mask option; the exact flag names, path layout and polarity are captured into `output/doctor.json` for the backend to consume | yes for mask-aware fusion (otherwise `mask_mode: full_frame` and a loud warning) |
| COLMAP CUDA build | sibling `cudart64_*.dll` present **or** a smoke `feature_extractor -h` reports GPU options | warn (dense disabled if absent) |
| Weights | every file in `weights/manifest.json` exists with matching sha256 | for the stages that need them |
| Disk | ≥ 20 GB free where `paths.output` lives; report SSD/HDD | warn |
| RAM/commit | physical ≥ 15 GB, commit limit ≥ 32 GB | warn |
| ffmpeg | present (only if `ingest.video` used) | no |
| Network | not contacted (local-only rule) | — |

---

## 11. Testing strategy

### 11.1 Layers

| Layer | Location | What it proves | Runtime budget |
|---|---|---|---|
| Unit | `tests/test_<stage>.py` | pure functions: EXIF parsing, pHash grouping, box→mask, box rescale to original pixels, config merge, cache key, alignment checker, GLB writer | < 60 s total |
| Stage (fixture) | `tests/stages/` | each stage runs on the committed fixture and produces its declared outputs | < 3 min total |
| Integration | `tests/integration/test_pipeline_cpu.py` | `configs/profiles/ci.yaml` end to end: `output/final/object.glb` exists, non-empty, loads in trimesh, and was built from `isolated_mesh.ply`  | < 5 min |
| Alignment | `tests/test_alignment.py` | invariants of §4 under simulated filtering, incl. `ABSENT` handling  | < 10 s |
| Contract | `tests/reconstruction/test_base_contract.py` (recon-specialist, but developer owns `base.py`) | a fake backend satisfies `ReconstructionResult.validate()`; bad results raise; `ABSENT` in `views` raises  | < 5 s |
| Camera contract | `tests/cameras/test_models_roundtrip.py`  | COLMAP model → `camera_models.json` → `ReconstructionInput` reproduces `C_world = −R_wcᵀ t_wc` and `K` in original pixels | < 5 s |

### 11.2 Fixture dataset (committed, tiny, synthetic)

`tests/fixtures/tiny_scene/` — **12 images, 640×480, 8-bit JPEG**, rendered once offline from a small
CC0 mesh (a 0.3 m cube-on-cylinder "widget") orbiting at 30° steps, ~1.1 MB total:

```
tiny_scene/
  images/            IMG_0001.jpg … IMG_0012.jpg     (+ one duplicate and one blurry image)
  masks/             IMG_0001.png …  (255=object/0=else, generated from the known silhouette)
  absent/            IMG_0013.jpg                    (scene without the object → MaskState.ABSENT)
  boxes.json         per-image box in ORIGINAL pixels + image_width/height, in place of a detector
  colmap/            sparse model (cameras.bin/images.bin/points3D.bin) generated once on CPU
  expected/          index.json, camera_models.json, masks.json, peak counts (regression fixtures)
```

The widget stands on a known plane, so the fixture also fixes the expected `up` result for the
test, and the 12 images carry a synthetic radial distortion so the mask-remap test  has
something to warp.

Synthetic **and** committed, so tests need no network, no GPU, no downloads, and are deterministic.
The mesh is not ground truth for quality claims — only for plumbing and alignment.

### 11.3 Required assertions

- **Integration**: `output/final/object.glb` exists and `st_size > 0`; `trimesh.load()` returns a scene
  with ≥1 geometry and ≥1 PBR material carrying an image texture; `metadata.json` parses and contains
  every key from §2.2; `evaluation.json` has `"ground_truth": false` when no GT was supplied.
- **Export provenance (P0 regression test)**: with `isolate.enabled: true` (a) a happy-path run
  records `metadata.geometry.source` ending in `isolated_mesh.ply` with `after_isolation: true`;
  (b) deleting `isolated_mesh.ply` makes `obj3d export` exit 3, write **nothing** into `final/`, and
  leave the previous `final/` untouched; (c) a unit test calls the resolver directly with `mesh.ply`
  and asserts it raises. This is the test that would have caught the P0.
- **Mask contract **: the 2-image smoke test on the distorted fixture asserts ≥95 % of fused points
  project inside the canonical mask in ≥1 view *before* Poisson; `metadata["mask_undistort"]` exists with
  `polarity_verified: true`; and `sha256(masks/*.png)` is identical before and after the whole run
  (canonical masks are never rewritten by a consumer).
- **Absent views **: the fixture's `absent/` image ends up as `mask_state: "absent"`,
  `mask_path: null`, `index.json` row `active: false, drop_reason: "no_mask"`, excluded from
  `ReconstructionInput.views`, counted in `masks.json.counts.absent`; constructing a `View` with
  `MaskState.ABSENT` inside a `ReconstructionInput` raises `ValueError`.
- **Camera round-trip **: `cameras.bin` → `camera_models.json` → `ReconstructionInput` gives the
  same camera centres (`C_world = −R_wcᵀ t_wc`, tolerance 1e-9) and `K`/`width`/`height` equal to the
  original image; a transposed-`R_wc` fixture fails the test (proof it is not symmetric).
- **Orientation **: on the fixture (known up) `metadata.up.applied` is `true` and the GLB's `+Y`
  extent equals the object height when `up_confidence ≥ up_confidence_min`; with a degenerate/shuffled
  cloud the metadata says `up.applied: false, up_axis_estimated: false` and the mesh is **not**
  re-rotated (no silent `-90° X`).
- **Held-out exclusion **: with `run.exclude_views = ["IMG_0007.jpg"]` (a) `cameras.stats.json`
  lists that name in `views_used` and `cameras` re-runs nothing when only the list changes
  (`status: skipped`); (b) `segment`…`export` each re-run and their `views_used` never contains it,
  while `masks.json` has `drop_reason: "held_out"` and `mask_path: null` for it; (c) the backend is
  handed a `ReconstructionInput` without that view, and a unit test asserting the excluded image/mask
  path is never opened passes with the files locked; (d) `run_manifest.json` and every `stats.json`
  agree on the excluded set; (e) a name that is not in `index.json` exits 2.
- **Alignment**: after simulating `active: false` on 3 views, image/mask/camera sets stay consistent;
  mask arrays match image shapes; `index.json` order unchanged; `camera_models.json` keeps the row but
  reports `active: false` (it is a join table, not a filtered list).
- **Cache**: running a stage twice with an unchanged config executes once (second run
  `status: skipped`); touching one image (`--force ingest`) invalidates only downstream stages; a
  config comment change does not invalidate.
- **CLI isolation**: `obj3d segment` never imports `obj3d.reconstruction` (asserted via
  `sys.modules`), proving detection/segmentation can run without reconstruction.
- **No network in tests**: a `conftest.py` autouse fixture monkeypatches `socket.socket` to raise, so
  any accidental download fails the test.
- **No GPU required**: markers `@pytest.mark.gpu` and `@pytest.mark.weights` skip instead of failing
  when the machine lacks them; CI runs the CPU set only.

---

## 12. Risks and open decisions

| # | Risk / decision | Why it matters | Recommendation (default) | Owner |
|---|---|---|---|---|
| 1 | **4 GB VRAM ceiling** for every model stage | SAM 2.1 large, DINOv2 large, 3DGS, Hunyuan all exceed it; OOM mid-stage wastes minutes | Ship `gpu_standard` with tiny/small models, batch 1, 1024 px; record peak VRAM per stage; treat "does not fit" as a valid, reported benchmark result | orchestrator/benchmark |
| 2 | **Identity matching without ground truth** | "same category" ≠ "same physical object"; a wrong seed poisons everything downstream | Mandatory human confirmation of the seed box + `require_confirmation: true` for ambiguous views; contact sheets as the evidence artefact | developer |
| 3 | **Masked SfM may register too few images** (textureless object, weak context) | object-only features can starve the mapper | `cameras.mask_mode: object_only` first, automatic full-frame retry when `registered_fraction < 0.6`, and `report.json` records which mode won | developer |
| 4 | **COLMAP dense RAM pressure** on 15.8 GB (single-channel) | fusion/Poisson can thrash the pagefile for tens of minutes | `max_image_size: 1600`, `geom_consistency: true`, `poisson_depth: 9`; document "close other apps"; fall back to sparse+Delaunay when wall-clock explodes | benchmark |
| 5 | **Texturing quality** — `colmap mesh_texturer` vs OpenMVS `TextureMesh` | untextured output fails acceptance | P1 ships COLMAP `mesh_texturer`; keep OpenMVS as a benchmarked alternative, not a dependency (AGPL, VC++ redist, CUDA toolkit) | developer/recon |
| 6 | **Python 3.15 is a dead end** (no `pycolmap`/`onnxruntime`/`open3d` wheels) | every stage would fail at import | Pin 3.12 venv before any code is written; `requires-python = ">=3.12,<3.14"` | orchestrator (approve 25.7 MB install) |
| 7 | **Windows path/quoting hazards** (spaces, 260-char limit, COLMAP arg parsing) | silent failures in `subprocess` | Always pass `list[str]` args, absolute paths, `creationflags=CREATE_NO_WINDOW`, short `work/` dirs; a unit test runs COLMAP on a path containing a space | developer |
| 8 | **Licences**: `ultralytics` AGPL-3.0, DepthAnything Base/Large CC-BY-NC-4.0, reference 3DGS non-commercial, **Hunyuan3D-2.1 territorial exclusion**  | a thesis may be published; contamination is irreversible. The Tencent Hunyuan Community Licence **"does not apply in the European Union, United Kingdom and South Korea"** (`LICENSE:2-4`, quoted in the licence audit) — that is a territorial ban, not merely "non-commercial" | Keep AGPL/NC/territory-restricted code in optional extras, never in the default path; **check the territory clause before any Hunyuan3D download**; record the licence of every weight in `metadata.json` | orchestrator |
| 9 | **GLB/OBJ scale and orientation** (COLMAP units are arbitrary) | a viewer shows a 0.01 m object or a 3 km one, and a fixed `-90° X` tips a car onto its side; "real-world-consistent" is an acceptance criterion | **Orientation resolved by up estimation**: estimate up from the sparse cloud, apply only above `up_confidence_min` 0.6, and report `metadata.up` honestly. **Scale stays open**: `export.apply_scale: auto` plus an explicit `scale: unscaled` flag when no metric prior exists; never silently claim metres | developer |
| 10 | **Object partially out of frame / occluded / absent** | silhouette evidence is one-sided, meshes get holes, and "not in this photo" has no representation | Keep partial/occluded views with `mask_state` set; exclude occluded views from photometric scoring only; **`ABSENT` views are deactivated with `drop_reason: "no_mask"` and never reach a backend** ; report counts in `masks.json` | developer |
| 11 | **Determinism**: RANSAC, thread counts, cuDNN | benchmarks must compare like with like | Fixed `seed`, fixed thread counts in profiles, `torch.use_deterministic_algorithms(True)` where it does not break COLMAP; record versions in every `stats.json` | benchmark |
| 12 | **Where intermediates live** (HDD repo vs SSD scratch) | dense stages are I/O-heavy on a 7200 rpm disk | Start on D: for simplicity; add `paths.scratch` only after measuring on the target machine | orchestrator |
| 13 | **Export could ship pre-isolation geometry** (was P0) | the one failure that silently violates AGENTS §1/§2 while every stage "succeeds" | Closed by contract: export reads `isolated_mesh.ply` when `isolate.enabled`, records `geometry.source`, and a provenance assertion + integration test fail the stage (exit 3) — §2 row 10, §11.3. Re-review must run that test | developer |
| 14 | **Isolation keeps background *behind* the object**  | a pure mask vote cannot distinguish the car from the wall 2 m behind it; Poisson then bridges them | Visibility test is mandatory (`isolate.visibility`): nearest surface within `depth_tolerance_rel` in ≥k views, from dense depth maps or a mesh z-buffer. If the chosen depth source is unavailable the stage **fails** rather than silently degrading to mask-vote-only | developer |
| 15 | **Held-out leakage is self-graded unless the pipeline enforces it**  | if only the harness deletes images, every "held-out" metric measures a pipeline that saw them; ISO-4 becomes meaningless | Contract now resolves `run.exclude_views` in the five honouring stages, keeps SfM whole, and publishes `run_manifest.json` + `stats.json.views_used` so the leak check can verify mechanically (§5.2, §7.1, §11.3). Benchmark owns the decisive lock/delete check | developer + benchmark |

### 12.1 Decisions frozen for Phase 1

1. **P1 stack = COLMAP-only**: `ingest → Grounding DINO tiny → DINOv2-s + SIFT identity → SAM 2.1
   small → preprocess → COLMAP 4.2.1 (masked SIFT, exhaustive, mapper) → identity_recheck →
   patch_match_stereo → stereo_fusion (consumer mask) → poisson_mesher → mesh_texturer → isolate →
   GLB`. OpenMVS deferred to a benchmarked alternative (licence/toolchain risk).
2. **Python 3.12 venv**, not 3.15/3.13.
3. **No 3DGS/AI backend in the default path**; P3/P4 are separate backends behind the same
   `base.py` contract, and "does not fit in 4 GB" is an acceptable documented outcome.
4. **Human confirmation gate** for the target seed and for ambiguous identity candidates (exit 5).

### 12.2 Design invariants and the checks that enforce them

| Invariant | Where it is specified | How a reader can check it |
|---|---|---|
| Export ships post-isolation geometry when isolation is enabled | §1.1 item 3, §2 row 10, §2.2 provenance, §11.3 | `metadata.geometry.after_isolation`/`source`; the export stage aborts on a stale isolate report |
| Held-out views narrow stages 4–10, never SfM | §1.1 item 4, §2 intro, §5.2, §8.2 | `run.exclude_views`, `run_manifest.json`, `stages.<stage>.views_used` |
| Masks are canonical original-pixel arrays; consumers never overwrite them | §2.3, §3.2, §4.3 | `sha256(masks/*.png)` is unchanged; `mask_undistort` is recorded in metadata |
| Isolation has no mask-vote-only path | §1.1 stage 9, §2 row 9, §5.2 | `isolate.visibility.source` is required |
| ABSENT is represented, never silently ignored | base.py `MaskState.ABSENT`, §2.3, §4 | the absent fixture view is inactive with `drop_reason: "no_mask"`; ABSENT in `views` raises |
| Identity is checked geometrically after SfM | §1.1 stage 7, §2 row 7, §5.2 | `identity_recheck` in the cache table and stage order; `n_revoked` in `stats_identity_recheck.json` |
| Camera intrinsics are per-view when the lens/model differs | §3.3, §2.1, §4.5 | `cameras/report.json.single_camera`; the round-trip test is asymmetric |
| Detection boxes are original-pixel rectangles with image size | §2.4, §2 rows 2/4, §6 | boxes carry `image_width`/`image_height`; out-of-image boxes are rejected |
| Output orientation is estimated, not hard-coded | §2.2.1, base.py orientation paragraph, §5.2 | `metadata.up`; no rotation is applied below the confidence threshold |
