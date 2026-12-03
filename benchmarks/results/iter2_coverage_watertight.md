# Iteration 2 — 66-view watertight result vs the 20-view baseline (Ignatius)

**What this is.** An independent measurement of the artefacts only: the delivered `output/final/`
(66-view result) and the run root `output/iter2_coverage/`, compared with the frozen 20-view
measurements in `iter1_p1_ignatius.json`. The pipeline was **not** re-run. Nothing below is copied from
a claim except where it is explicitly labelled *pipeline-reported*.

**Provenance.** The artefacts were produced by the **local iteration-2 working tree before
publication** (that tree was uncommitted; the measurement checkout's git HEAD was `1b41fbf` on
`feat/benchmark-results-p1`, so the `code_commit` embedded in the old metadata, `cbe3bbe`, came from
the orchestration repository and is not authoritative). The iteration-2 code is published on
`feat/watertight-coverage` at **`c0e4239`**; these measurements were **not** re-run on that commit.
Run `iter2_coverage`, created `2026-12-03T18:29:17Z`; export config hash `sha256:fae4b9d6…`;
`metadata.geometry.source_sha256` = SHA-256 of `iter2_coverage/…/isolated_textured.obj` on disk
(**match**). 66 source images, stride 4 over the 263-image set. The published branch fixes the two
provenance defects recorded in §8: `geometry.source` is output-relative, and `code_commit` now
resolves to this pipeline checkout.

**Verdict in one line.** The 66-view result is **closed** (0 boundary edges, 1 component, euler 2) where
the 20-view result was open (2,731 boundary edges, euler −35), and it is **much cheaper on disk** — but
closure came from a tighter Poisson trim plus a 203-face inferred fill, so it is **5.2× coarser per unit
of surface**, and the headline isolation number (**2.06 %**) is **not independently reproducible** from
the artefacts (my projection-only proxies give 7.9–15.7 %).

---

## The defining numbers

| # | Number | Status |
|---|---|---|
| 1 | **58,120 faces, 29,062 welded vertices, 1 component, watertight** (0 boundary edges, 0 non-manifold, euler 2) — of which **203 faces (0.35 %) are inferred** hole fill over 10 loops | measured (topology recomputed) |
| 2 | **Contamination 2.06 % `PROXY`** (pipeline, visibility-filtered) — **not reproduced**: 7.87 % all-faces, 15.71 % front-facing, 9.11 % centroid z-buffer | contested, see §2 |
| 3 | **66/66 cameras, 1.0983 px** mean reprojection; 51,130 points; track 4.17; SfM **3,143.5 s** (matching 2,926 s) | measured (pipeline-reported numerics) |

## 1. Geometry of the delivered result

| Metric | Value |
|---|---|
| meshes / faces | **1 / 58,120** |
| vertices in the GLB | **173,761** (99.7 % of the 174,360 triangle corners → almost non-indexed) |
| vertices after welding UV/normal seams | **29,062** (metadata agrees exactly) |
| edges (welded) | 87,180 |
| **boundary edges / loops** | **0 / 0** |
| non-manifold edges | 0 |
| components | **1** |
| **euler characteristic** | **2** (genus 0, a closed surface) |
| `trimesh.is_watertight(GLB as loaded)` | **False** — the seams are real boundaries in the file |
| watertight after welding | **True** |
| winding consistent | True |
| bbox (exported, centred) | ±0.746545 / ±1.429631 / ±0.666872 → extent **1.4931 × 2.8593 × 1.3337**, diagonal 3.4905 |
| surface area | 10.5064 units² (units **unscaled**) |
| UV array / texture | `(173,761, 2)` / **2048 × 1206 px** (2,469,888 texels) |
| faces with non-degenerate UV area | **57,621 (99.14 %)**; 499 degenerate (0.86 %) |
| atlas utilisation / texel density | **35.5 %** ≈ **15.09 texels per face** |
| hole fill | 10 loops, **203 faces + 10 vertices**, `filled_fraction_of_output = 0.00349`, method `boundary_loop_fan`, `watertight_before: false → after: true` |
| files | GLB **5,895,512 B** · OBJ 17,855,945 · PLY 7,706,310 · MTL 138 · PNG 1,721,535 · metadata 15,051 · evaluation 934 · stats 2,177 → **33,197,602 B (31.7 MiB)** |

`output/final/` also contains 4 viewer files (956,674 B, including a 955 KB `model-viewer.min.js`).
They are not pipeline artefacts and are **excluded from every size above**.

**Watertightness is a property of the welded geometry, not of the file.** The GLB keeps one vertex per
UV corner, so a consumer that calls `is_watertight` on the loaded mesh gets `False`. This is the same
trade-off the export fix made for size; it should be stated in the deliverable, because "watertight"
in the metadata and `is_watertight` in trimesh now disagree.

## 2. Isolation — and a number I could not reproduce

Pipeline-reported (`isolate/report.json`, `proxies`):

| | value |
|---|---|
| faces in → observed → out | 58,600 → 57,917 → **58,120** |
| removed | visibility **659**, components **24** faces (9 components < 500 faces), mask vote 0, plane 0 |
| mask support | p50 **53 of 66** views (p5 = 24, p95 = 63) |
| visibility votes | p50 **23 of 66** (p5 = 12, p95 = 33) |
| plane | **not removed** — support 0.127 < 0.15 (pedestal still attached) |
| **contamination** | **2.058 %** `PROXY` (observed faces only) |

My independent checks (face-centroid projection into the 66 canonical masks, ≥ 50 % of visible views
outside — the same method that agreed with the pipeline on the 20-view run):

| variant | contamination |
|---|---|
| pipeline (visibility-filtered, own z-buffer) | **2.06 %** |
| projection, all faces, no occlusion test | **7.87 %** (4,572 / 58,120) |
| projection, front-facing only | **15.71 %** |
| projection, centroid z-buffer visibility | **9.11 %** |

**Per-view the two methods agree**: pipeline mean inside-mask fraction **0.8601** (range 0.7363–0.9650)
vs mine **0.8616** (0.7381–0.9642). So the projection is not the problem; the **visibility weighting**
is. The pipeline counts a face only in the views where it is the nearest surface (p50 23 of 66 views);
my projection-only proxies cannot reproduce that filter, and my centroid z-buffer is too permissive
(mean 50 visible views, because centroids rarely collide on a pixel).

**Verdict: 2.06 % is a pipeline proxy, not a benchmark-verified number, and it must not be compared
with the 20-view 3.02 % as if both were measured the same way.** The 20-view agreement (3.02 % vs
2.91 %) does not validate the 66-view figure. Fix: publish per-face visibility votes (or the per-face
outside fraction) so the proxy is recomputable from artefacts.

## 3. Cameras (66 views, COLMAP 4.2.1)

| Metric | 66-view |
|---|---|
| registered | **66 / 66 = 100 %**, 1 component of 66 images, 0 unregistered |
| reprojection error | **mean 1.0983 px**, median of image means 1.1637, p95 1.3914 |
| 3D points / track length | **51,130** / **4.1665** (3,227.8 observations per image) |
| camera / matcher | OPENCV, single camera, exhaustive, `max_image_size 1600`, GPU SIFT |
| SfM cost | features 64.08 s + **matching 2,926.32 s** + mapping 152.97 s = **3,143.37 s** |
| peak RSS / VRAM (cameras) | **10,910.5 MB** / **1,774 MB** |

## 4. Performance, and a fair comparison with the 20-view run

| stage | 66-view runtime | peak RSS | peak VRAM |
|---|---|---|---|
| ingest | 9.03 s | 84.9 MB | 480 MB |
| detect | 104.34 s | 1,522.9 MB | **3,265 MB** (80 % of 4 GB) |
| identity | 46.63 s | 991.0 MB | 357 MB |
| segment | 34.93 s | 1,211.7 MB | 1,085 MB |
| preprocess | 0.01 s | 43.1 MB | 161 MB |
| **cameras (SfM)** | **3,143.50 s** | **10,910.5 MB** | 1,774 MB |
| identity_recheck | 3.26 s | 245.2 MB | 161 MB |
| reconstruct | 278.82 s | 1,049.6 MB | 550 MB |
| isolate | 13.12 s | 408.8 MB | 162 MB |
| **export** | **498.36 s** | **6,547.8 MB** | 212 MB |
| **total** | **4,132.0 s (68.9 min)** | **10,910.5 MB** | **3,265 MB** Δ 3,075 |

**The comparison must be stated carefully.** The 20-view run reported **189.7 s** for all ten stages, but
it **reused a cached COLMAP model** (0.16 s) — its SfM cost is not in that number and is unknown from
these artefacts. The 66-view run ran SfM for real: **3,143.5 s, 76 % of its total**.

| fair comparison | 20-view | 66-view | ratio |
|---|---|---|---|
| views | 20 | 66 | 3.3× |
| SfM (cameras) | reused, 0.16 s | 3,143.5 s | — |
| everything except SfM | **189.7 s** | **988.5 s** (4,132.0 − 3,143.5) | **5.2×** (1.57× per view) |
| end-to-end | ≥ 189.7 s + unknown SfM | **4,132.0 s** | not like-for-like |

Two anomalies worth flagging:

- **Export is 33× slower and 10× heavier than the 20-view export** — 498.4 s / 6,547.8 MB for a 58,120-face,
  5.9 MB GLB against 14.9 s / 645.1 MB for a 230,741-face, 6.7 MB GLB. The log shows load 18:20:59 →
  rotated 18:21:01 → done 18:29:18 with no intermediate events, so the time is inside the
  geometry/atlas writing, not mesh loading. The config hashes differ (`fae4b9d6` vs `5bbf94c7`), so the
  two exports did not run the same configuration; the artefacts do not say which step dominated.
- **Peak VRAM is detect, not cameras** (3,265 MB vs 1,774 MB) — 80 % of the 4 GB card, so the 66-view
  run has almost no VRAM headroom.

## 5. 20-view vs 66-view — the delta table

| metric | 20-view (iter1c_tune) | 66-view (iter2_coverage) | Δ |
|---|---|---|---|
| views used | 20 | 66 | +3.3× |
| faces | 230,741 | **58,120** | **−74.8 %** |
| vertices (welded) | 116,701 | **29,062** | −75.1 % |
| vertices in GLB | 166,527 | 173,761 | +4.3 % |
| components | 1 | 1 | — |
| watertight | **no** | **yes** | closed |
| boundary edges / loops | **2,731 / 22** | **0 / 0** | −100 % |
| euler characteristic | −35 | **+2** | genus 0 |
| inferred hole fill | none | **203 faces (0.35 %), 10 loops** | new |
| surface area | 7.965 units² | **10.506 units²** | +31.9 % |
| faces per unit area | **28,969** | **5,532** | **−80.9 %** (5.2× coarser) |
| bbox extent | 1.4236 × 2.9641 × 1.9010 | 1.4931 × 2.8593 × 1.3337 | −8.1 % diagonal |
| texture atlas | 2048 × 645 (1.32 M px) | **2048 × 1206 (2.47 M px)** | +87 % |
| texels per face | 0.48 | **15.09** | ×31 |
| UV-usable faces | 98.66 % | **99.14 %** | +0.5 pp |
| degenerate UV faces | 3,094 | 499 | −84 % |
| cameras | 20/20 = 100 % | 66/66 = 100 % | — |
| mean reprojection | **0.8224 px** | **1.0983 px** | **+33.5 %** |
| points3d / track | 19,184 / 4.116 | **51,130 / 4.1665** | +166 % / +1.2 % |
| contamination (pipeline proxy) | 2.913 % | 2.058 % | −0.86 pp (methods differ, see §2) |
| contamination (independent) | 3.017 % | 7.87 % | **not comparable** |
| reconstruct | 97.81 s / 759 MB | 278.82 s / 550 MB | +185 % / −28 % |
| isolate | 13.53 s | 13.12 s | −3 % |
| export | **14.90 s / 645 MB** | **498.36 s / 6,548 MB** | **+3,245 % / +915 %** |
| pipeline total | 189.7 s (SfM reused) | 4,132.0 s (SfM real) | not like-for-like |
| final GLB | 6,662,400 B | **5,895,512 B** | −11.5 % |
| all final files | 44,427,052 B | **33,197,602 B** | −25.3 % |

The 20-view boundary numbers are re-measured here from `iter1c_tune/…/isolated_mesh.ply`
(**2,731 edges / 22 loops / euler −35**); the report quoted 2,705 / 23. I cannot reconcile the 1 %
difference because the 20-view exported GLB was overwritten by this 66-view result; the welded PLY is
the only surviving 20-view geometry.

## 6. The real trade-off: closure vs detail

The 66-view mesh is **not more detailed** — it is *closed*. It has **5.2× fewer faces per unit of
surface** (5,532 vs 28,969 faces/unit²) while covering **31.9 % more area**, because the run used a
tighter Poisson trim (**4.0** vs 6.0) plus visibility isolation and then filled 10 boundary loops. What
it buys is a genus-0, watertight surface with 1 component; what it costs is surface sampling.

The alternative kept in the run's work directory makes the trade-off concrete:

| mesh | faces | vertices | watertight |
|---|---|---|---|
| shipped Poisson (trim 4.0 + isolate + fill) | **58,120** | 29,062 (welded) | **yes** |
| Delaunay alternative (`work/textured_alt_delaunay/mesh.ply`) | **306,844** | 254,113 | **no** |

So "58k watertight Poisson vs 307k open Delaunay" is real (306,844 measured), and the choice is exactly
closure versus 5.3× the surface samples on an open mesh.

## 7. What remains unmeasurable

- **Accuracy**: no ground-truth mesh for Ignatius → Chamfer, F-score, completeness, normal consistency
  are `N/A`. Nothing here says the statue is the right shape.
- **The 203 inferred faces (0.35 %)** close the underside/base that was never photographed. They are a
  topological convenience, not measured geometry, and no image can validate them.
- **Contamination is contested** (§2): 2.06 % is pipeline-reported and visibility-filtered; my proxies
  say 7.9–15.7 %. Neither is ground truth.
- **Rendering**: no renderer here (pyrender/pyglet/Blender absent) → PSNR/SSIM/LPIPS and rendered
  silhouette IoU are not available.
- **Out-of-sample anything**: all 66 views were used (`views.excluded = []`), so every image-based
  number is in-sample; the harness's L1/L3 leak checks were not run for this cell.
- **Scale**: unscaled SfM units, not metres.
- **Pedestal**: still present; the plane test rejected it (support 0.127 < 0.15).

## 8. Defects recorded

| # | Severity | Finding |
|---|---|---|
| 1 | **P1** | Export 498.4 s / 6.5 GB RSS for a 58k-face, 5.9 MB GLB — 33× slower and 10× heavier than the 20-view export of a 4× larger mesh. Cause not identifiable from the artefacts; needs the export config diff (`fae4b9d6` vs `5bbf94c7`) and a profile of the write path |
| 2 | P2 | `trimesh.is_watertight` on the delivered GLB is **False** (173,761 vertices for 58,120 faces); "watertight" is true only after welding seams. State it in the deliverable or index the GLB by position |
| 3 | P2 | Contamination proxy not reproducible from artefacts (2.06 % vs 7.87–15.71 %); publish per-face visibility votes |
| 4 | P2 | `geometry.source` and the isolate artefact paths are absolute Windows paths again (the 20-view fix used repository-relative paths) |
| 5 | P3 | `metadata.method.code_commit` is still the orchestration repo's hash (`cbe3bbe`), not the pipeline repo's (`1b41fbf`) |
| 6 | P3 | `output/final/` holds 4 viewer files (956,674 B, incl. a 955 KB JS bundle) that are not pipeline artefacts |
| 7 | P3 | Peak VRAM 3,265 MB of 4,096 (80 %) — the 66-view run leaves almost no headroom |

## 9. Reproduce

```powershell
# point at the run root that holds the artefacts (not committed)
$env:OBJ3D_OUTPUT = "<run-root>/output"
python benchmarks/results/iter2_coverage_measure.py
python -m benchmarks.run selfcheck
```
