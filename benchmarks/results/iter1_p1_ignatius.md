# Iteration 1 — P1 baseline on Ignatius (measured after the PR #31 export fix)

**What this is.** An independent measurement of the artefacts the P1 pipeline produced: the delivered
`output/final/` and the run root `output/iter1c_tune/` (cameras, reconstruction, isolation, masks). The
pipeline was **not** re-executed; the final artefacts were re-exported by PR #31 and re-measured here.
Every number is read from those artefacts or computed from them by
`benchmarks/results/iter1_p1_ignatius_measure.py` (trimesh/numpy/PIL from an unrelated venv, no
pipeline imports).

**Code provenance.** Pipeline repo `D:/UNI/THESIS/3d-model-transformation`, branch `feat/p1-pipeline`,
head **`ab6589f`** (PR #31, export fix), working tree **clean** at measurement — so this commit pins the
code. Export config hash `sha256:5bbf94c7…` (was `sha256:f0ab562e…` before the fix).

**Scene.** `datasets/ignatius/images`, 20 views (000001–000020, 1920×1080), all 20 used. No held-out
views were excluded (`run_manifest.views.excluded = []`), so **every image-based number is in-sample**.

**Verdict in one line.** The object is unchanged — the same 230,741-face, one-component mesh — and the
export now writes it **4.2× smaller** (~6.7 MB GLB instead of 17.2 MB) in **14.9 s instead of 190 s**,
dropping the pipeline's memory peak from 9.6 GB to 1.5 GB. It is still not watertight, still carries its
pedestal, and about **3 % of its surface** still projects outside the object masks. No ground truth
exists, so accuracy remains unknown and every geometric similarity claim is a proxy.

---

## The three numbers that define this baseline (unchanged by the export fix)

| # | Number | Meaning |
|---|---|---|
| 1 | **230,741 faces, 1 connected component** (100 % of the area after position welding) | the object exists as one piece |
| 2 | **3.02 % contamination `PROXY`** (6,962 / 230,741 faces outside the masks in ≥ 50 % of their visible views) | what still looks like "not the object"; pipeline estimate 2.91 % |
| 3 | **20/20 cameras registered, 0.82 px mean reprojection error** | the geometry is supported by a consistent camera solution |

Geometry is bit-identical to the pre-fix measurement: `metadata.geometry.source_sha256` =
`5ab76525fc550dce…` is the same isolated mesh, and its SHA-256 still matches
`reconstructions/photogrammetry/isolated_textured.obj` on disk. **Only encoding, file size and export
cost changed.**

## 1. Geometry (`output/final/object.glb`)

| Metric | Value |
|---|---|
| meshes | **1** |
| faces | **230,741** |
| vertices | **166,527 — indexed** (was 692,223 = 3 × faces, non-indexed) |
| dedup effect | 166,527 / 692,223 = **24.1 %** of the non-indexed count; **116,694 unique positions** after welding |
| UVs | present, `(166,527, 2)`, all inside [0,1] |
| faces with non-degenerate UV area | **227,647 (98.66 %)**; 3,094 (1.34 %) degenerate at `1e-12` (pipeline reports 3,093 — one face at the threshold) |
| texture | 1 atlas **2048 × 645 px** (1,320,960 texels), embedded |
| atlas utilisation | **8.39 %** ≈ **0.48 texels per face** |
| bbox (exported frame, centred) | min −0.7118/−1.4820/−0.9505 · max 0.7118/1.4820/0.9505 |
| extent | **1.4236 × 2.9641 × 1.9010**; diagonal 3.7982 (units **unscaled**, not metres) |
| surface area | 7.9651 units² |
| watertight | **no** (open surface); winding consistent: yes |
| components after welding `1e-6·diag` | **1** (662,614 → 116,701 unique positions; largest = 100 % of area) |
| GLB components after welding | **1** (116,694 unique positions) |
| convex-hull volume | 3.1764 units³ |
| files | GLB **6,662,400 B** · OBJ **27,531,081 B** · PLY **9,661,024 B** · MTL 138 B · PNG 561,671 B · metadata 6,636 B · evaluation 2,755 B · stats 1,347 B → **44,427,052 B (42.4 MiB)** |

`metadata.geometry.components` is now **1** (was 0 — a reporting bug fixed by PR #31), and
`texture.coverage` is now labelled `coverage_is_proxy: true` with its detail block.

### Before → after the export fix (same geometry, different encoding)

| | before (PR #29 export) | after (PR #31) | Δ |
|---|---|---|---|
| exported vertices | 692,223 (non-indexed) | **166,527 (indexed)** | −75.9 % |
| GLB | 17,176,348 B | **6,662,400 B** | **−61.2 %** |
| OBJ | 72,087,268 B | **27,531,081 B** | −61.8 % |
| PLY | 30,688,864 B | **9,661,024 B** | −68.5 % |
| all final files | 120,522,258 B (114.9 MiB) | **44,427,052 B (42.4 MiB)** | **−63.1 %** |
| export runtime | 190.14 s | **14.90 s** | −92.2 % |
| export peak RSS | 9,585.9 MB | **645.1 MB** | −93.3 % |
| pipeline peak RSS | 9,585.9 MB (export) | **1,517.6 MB (detect)** | −84.2 % |
| pipeline total, 10 stages | 364.8 s | **189.7 s** | −48.0 % |
| GLB bytes per face | 74.4 | **28.9** | −61.2 % |

The numbers above the line are **history**; the current baseline is the right-hand column.

## 2. Isolation (`PROXY` in both rows — the mesh is unchanged, so these did not move)

| | pipeline (`isolate/report.json`) | independent re-measurement |
|---|---|---|
| method | mask vote + z-buffer visibility + plane + component support | face-centroid projection into the 20 SAM masks, no occlusion test |
| faces in → out | 232,890 → **230,741** (2,149 removed = 0.92 %) | 230,741 measured |
| components | 31 → **1** | **1** after welding |
| mask support | p50 **19 of 20** views (p5 = 11) | 100 % of faces project into ≥ 2 images |
| plane removed | **no** — dominant plane is vertical (87.3° from up, 18.9 % support) | — |
| contamination | **2.913 %** | **3.017 %** (6,962 faces); front-facing-only **4.26 %** |
| per-face mean outside fraction | — | 8.50 % |
| per-view inside-mask fraction | 85.5–98.2 % of all faces | 85.2–98.6 %, mean **91.5 %** |

Both contamination numbers are **in-sample** (the masks that drove isolation are the masks used to
score it) and **occlusion-free** (geometry behind the object that projects inside the silhouette counts
as clean), so 3 % is a **lower bound** on what a held-out view would show.

## 3. Cameras (`cameras/report.json`, COLMAP 4.2.1 via pycolmap) — unchanged

| Metric | Value |
|---|---|
| registered | **20 / 20 = 100 %**, 0 unregistered, 1 component of 20 images |
| reprojection error | **mean 0.8224 px**, median of image means 0.868 px, p95 1.0237 px |
| per-image range | 0.6903 – 1.0596 px |
| 3D points | 19,184; mean track length **4.116**; 3,948 observations/image |
| camera | 1 × OPENCV, fx 1203.6 / fy 1252.6, cx 960 / cy 540, distortion 0 |
| features | exhaustive matcher, max_image_size 2000, GPU SIFT |
| model reuse | `reused_existing_model: true`, 0.16 s → SfM not measured here |

## 4. Rendering — **not measured**

No offscreen renderer exists here (`pyrender`, `pyglet`, Blender all absent), so masked PSNR / SSIM /
LPIPS and rendered silhouette IoU are **not available** and none is reported. The per-view projection
coverage in §2 is a `PROXY` for silhouette agreement, not a render comparison.

## 5. Performance (per-stage `stats*.json`; 10 stages now, including the suffixed files)

| stage | runtime | peak RSS | peak VRAM |
|---|---|---|---|
| ingest | 1.02 s | 69.7 MB | 448 MB |
| detect | 29.51 s | **1,517.6 MB** | **2,996 MB** (73 % of 4 GB) |
| identity | 8.24 s | 983.9 MB | 643 MB |
| preprocess | 0.01 s | 43.5 MB | 448 MB |
| cameras | 0.16 s | 94.3 MB | 448 MB |
| identity_recheck | 0.37 s | 102.2 MB | 448 MB |
| segment | 24.14 s | 1,210.3 MB | 1,371 MB |
| reconstruct | 97.81 s | 440.2 MB | 759 MB |
| isolate | 13.53 s | 649.4 MB | 448 MB |
| export | **14.90 s** | 645.1 MB | 448 MB |
| **sum** | **189.68 s (3.2 min)** | **1,517.6 MB** | **2,996 MB** (Δ 2,548) |

The pipeline's own `evaluation.json` reports `pipeline_total_runtime_s = 187.091`, with
`export_runtime_s = 12.312` (an in-process timer) against `stats.json`'s 14.90 s for the same stage. This
report uses `stats.json`. **Export is no longer the memory peak** — detect is, at 1.5 GB RSS and 3.0 GB
VRAM.

Output: 42.4 MiB of final artefacts (was 114.9 MiB). The run tree still holds the dense `work/`
directory; its size is dominated by depth maps, not by the export.

## 6. Comparison 1d → 1e → 1f (only numbers that exist in the run notes)

| metric | 1d (9 views) | 1e (20 views) | 1f (20 views, trim 6 + isolate, PR #31 export) |
|---|---|---|---|
| mesh faces | 2,694 | 61,908 | **230,741** |
| components | 1 (a 0.15-unit pocket) | 20 (largest 32 %) | **1** |
| reconstruct-stage vertices | 1,580 | 35,773 | 117,651 |
| final exported vertices | — (no export) | — (no isolation) | **166,527 indexed** |
| extent | 0.151 × 0.187 × 0.240 | 1.271 × 2.233 × 1.056 | **1.337 × 2.970 × 2.376** (pre-export frame) |
| texture pixels | 8,832 | 282,624 | **1,320,960** |
| fused points | 22,095 | 40,431 | 40,445 |
| reconstruct runtime | 29 s | 91 s | 97.8 s |
| reconstruct VRAM | 635 MB | 759 MB | 759 MB |
| final GLB | — | 4,585,008 B (un-isolated) | **6,662,400 B (isolated, indexed)** |

Read this as **"the object stopped being a fragment, then stopped being expensive"**: 1d was a small
patch, 1e had the right size but 20 disconnected shells, 1f is one surface with a bounded export cost.

## 7. What this does **not** prove

- **No geometric accuracy.** Ignatius has no ground-truth mesh: Chamfer, F-score, accuracy and
  completeness are **unmeasurable**. Nothing here says the statue is the right *shape*.
- **The pedestal/base is retained.** `plane_removed: false` — the dominant plane is vertical (87.3° from
  up), so the guard correctly refused it. Removing the base needs a semantic or plane rule.
- **3 % contamination is a lower bound** (in-sample, occlusion-free).
- **The surface is open** (`is_watertight: false`): 20 views cannot see the back, so volume and any
  "solid" reasoning are invalid.
- **Rendering quality is unmeasured** (no renderer). Texture *coverage* is 98.7 % by UV area, but the
  atlas gives ~0.48 texels per face.
- **Scale is arbitrary** (`units.scale: "unscaled"`); extents are SfM units, not metres.
- **SfM was not measured** (model reused); the 3.2 min total excludes the ~8 min camera estimation.
- **No held-out protocol was applied** (all 20 views used), so no number here is out-of-sample and the
  harness's L1/L3 leak checks were not run for this cell.

## 8. Not written to `history.csv` — and why

The 60-column schema requires a `snapshot_sha256` and a `split_fingerprint`; this run has neither (it
predates the harness, and all 20 views were used with `n_held_out = 0`). Rather than invent provenance,
the measurement lives in `benchmarks/results/iter1_p1_ignatius.json` with the SHA-256 of every delivered
file.

## 9. Defects and risks

| # | Severity | Status | Finding |
|---|---|---|---|
| 1 | — | **fixed by PR #31** | `metadata.geometry.components` was 0, is now 1; geometry source is a relative path; texture coverage is labelled a proxy with detail; GLB is indexed |
| 2 | P2 | open | `camera_models.json` marks 9/20 views `active` (stale from 1d) while the run used 20 |
| 3 | P2 | open | Pedestal retained (§7). |
| 4 | P3 | open | `evaluation.json` still says `"export-only build: an external mesh was provided, no reconstruction stage ran"` while reporting a 10-stage pipeline total; its `peak_rss_mb = 454.3` is the export process peak, not the pipeline peak (detect, 1,517.6 MB) |
| 5 | P2 | open | Atlas 2048 × 645 for 230,741 faces ≈ 0.48 texels/face; 1.34 % of faces have degenerate UVs |
| 6 | P3 | open | Two runtimes for export (14.90 s stage vs 12.31 s in-process); harmless but worth one source of truth |

## 10. Reproduce

```powershell
# measurement only (no pipeline run); needs trimesh/numpy/PIL
D:\UNI\THESIS\pr29-test\.venv\Scripts\python.exe benchmarks\results\iter1_p1_ignatius_measure.py
python -m benchmarks.run selfcheck      # harness contract still passes
```
