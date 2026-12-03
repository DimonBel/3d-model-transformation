# Results and reproducibility

This is the measured record of the delivered P1 photogrammetry result, the iteration-2 66-view
comparison and the P3 Gaussian-splatting spike. Every number below comes from an artefact in
`benchmarks/results/` or from the delivered files; the source of each table is named. There is **no
ground-truth mesh** for the Ignatius scene, so these numbers describe the produced mesh, not its
geometric accuracy.

All paths are relative to the repository root. `output/`, `datasets/` and `weights/` are gitignored:
the photos, model weights and rendered artefacts are not part of the repository.

## What is delivered

| artefact | path | size | role |
|---|---|---:|---|
| display GLB | `output/final/object.glb` | 5,973,216 B (5.97 MB) | the object the user opens; smooth postprocess, double-sided, inferred texture gaps filled |
| raw pipeline GLB | `output/final/object_pipeline.glb` | 5,895,512 B (5.90 MB) | the unmodified export of the pipeline, kept for comparison |
| geometry-only PLY | `output/final/object_closed.ply` | 1,569,551 B (1.57 MB) | welded, watertight geometry without the texture atlas |
| textured OBJ | `output/final/object.obj` + `.mtl` + `.png` | 17,855,945 B OBJ | editable exchange format |
| metadata | `output/final/metadata.json`, `evaluation.json`, `stats.json` | - | scale, method, config hash, hole fill, isolation and performance records |
| offline viewer | `output/viewer/viewer_offline.html` | - | GLB embedded in the page; no server needed |
| local-server viewer | `output/viewer/start_viewer.bat` | - | serves `output/` on `http://localhost:8080/viewer/viewer.html` |

**Viewer instructions.** Double-click `output/viewer/viewer_offline.html` for the offline preview.
For the local-server option, run `output/viewer/start_viewer.bat` and leave the console open. In
Blender, use *File -> Import -> glTF 2.0* and select `output/final/object.glb`; the object is centred
at the origin with Y up. The geometry-only verification file is `output/final/object_closed.ply`.

## P1 - 20-view baseline

Source: `benchmarks/results/iter1_p1_ignatius.{json,md}`. Scene: 20 photos (`datasets/ignatius`),
all 20 used.

| metric | value |
|---|---|
| faces / components | **230,741 / 1** |
| topology | **open** - 2,731 boundary edges, 22 boundary loops, Euler characteristic -35 |
| watertight (position-welded) | **false** |
| cameras | **20 / 20 registered (100 %)**, one component |
| mean reprojection error | **0.8224 px** (median of image means 0.868 px, p95 1.0237 px) |
| sparse points / track length | 19,184 / 4.116 |
| welded vertices | 116,701 |
| bbox extent | 1.4236 x 2.9641 x 1.9010 (unscaled SfM units) |
| surface area | 7.9651 units2 |
| contamination `PROXY` | pipeline 2.913 %, independent 3.017 %, front-facing-only 4.26 % |
| pedestal | **retained** - the dominant plane is vertical (87.3 deg from up), so the plane guard refused it |
| export | GLB 6,662,400 B; export 14.90 s, 645.1 MB peak RSS |
| pipeline total | 189.7 s (cameras reused a cached COLMAP model; SfM is not in that total) |

The 20 views do not see the back of the object. This run is the reason iteration 2 exists.

## Iteration 2 - 66-view watertight result

Source: `benchmarks/results/iter2_coverage_watertight.{json,md}`. Scene: 66 frames, every fourth
frame of the 263-frame Ignatius capture (`datasets/ignatius66/images`), all 66 used.

| metric | value |
|---|---|
| faces / components | **58,120 / 1** |
| welded vertices | **29,062** |
| topology | **watertight** - 0 boundary edges, 0 boundary loops, 0 non-manifold edges, Euler characteristic **2** |
| inferred hole fill | **203 faces (0.35 %)**, 10 loops, method `boundary_loop_fan`; watertight before false -> after true |
| cameras | **66 / 66 registered (100 %)**, one component |
| mean reprojection error | **1.0983 px** (median of image means 1.1637 px, p95 1.3914 px) |
| sparse points / track length | 51,130 / 4.1665 |
| SfM cost | **3,143.5 s total**; features 64.1 s + **matching 2,926.3 s** + mapping 153.0 s |
| surface area | 10.5064 units2 -> **5,532 faces per unit area** (5.2x coarser than the 20-view mesh) |
| bbox extent | 1.4931 x 2.8593 x 1.3337 (diagonal 3.4905) |
| texture atlas | 2048 x 1206 px; 99.14 % of faces have non-degenerate UV area; **15.09 texels per face** |
| contamination `PROXY` | pipeline **2.06 %** (visibility-filtered); independent projection proxies **7.87 % all-faces, 15.71 % front-facing, 9.11 % centroid z-buffer** - contested, see below |
| final files | GLB 5,895,512 B; all pipeline files 33,197,602 B (31.7 MiB) |
| export | 498.36 s, 6,547.8 MB peak RSS |
| pipeline total | 4,132.0 s (68.9 min), SfM was run for real |

**Closure has a cost.** The 66-view mesh is closed because Poisson was trimmed tighter (`poisson_trim`
4.0) and 203 faces were added by the isolation hole fill, not because it recovered more surface. It
covers 31.9 % more area with 74.8 % fewer faces, i.e. **5.2x fewer faces per unit of surface**. The
alternative kept in the run work directory is 306,844 Delaunay faces and is not watertight.

**The isolation number is not independently reproducible from the artefacts.** The pipeline counts a
face only in views where it is the nearest surface (median 23 of 66 views); projection-only proxies
cannot reproduce that visibility filter and give 7.9-15.7 %. `2.06 %` is a pipeline `PROXY`, not a
benchmark-verified figure, and must not be compared directly with the 20-view `3.02 %`.

**Watertight is a property of the welded geometry, not of the GLB file.** The GLB keeps one vertex per
UV corner (173,761 vertices for 58,120 faces), so `trimesh.is_watertight` on the loaded GLB is
`False`. After welding positions (29,062 vertices) it is `True`: 0 boundary edges, 0 non-manifold
edges, 1 component, Euler 2.

## Delivered display GLB

The delivered `output/final/object.glb` is the raw pipeline GLB plus the display postprocess
documented in [`POSTPROCESS.md`](POSTPROCESS.md):

- texture-gap fill: empty atlas texels get the colour of the nearest valid texel (the filled texture is
  **inferred**, not observed);
- position-welded Laplacian smoothing: `lamb = 0.3`, 2 iterations, volume constraint; smoothed
  positions are mapped back to the original vertices;
- face indices, vertex count and UVs are unchanged; the material is `doubleSided`;
- the welded geometry is still watertight (58,120 faces, 29,062 welded vertices, 0 boundary edges).

`object_pipeline.glb` is the raw export, and `object_closed.ply` is the geometry-only watertight mesh.
Smoothing is a display operation: it moves vertices slightly and is **not** measured geometry. The
filled texture is an extrapolation from visible texels; black gaps become plausible colour, not
recovered detail.

## P3 - gs3d Gaussian-splatting spike

Source: `benchmarks/results/gs3d_spike_2500.{json,md}` and
`docs/reconstruction/gs3d_spike.md`. Scene: 20 Ignatius views at 480 px, 17 train / 3 held out.

| metric | value |
|---|---|
| iterations | 2,500 |
| Gaussians | 1,910 initial -> 116,313 before export -> **114,969 exported** |
| peak torch VRAM | 1,374 MB reserved / 292.9 MB allocated |
| peak whole-card VRAM | **1,897 MB** of 4,096 MB |
| train wall clock | **971.0 s** (16.2 min), 0.51 s/iteration steady |
| held-out PSNR / SSIM (object mask) | **28.12 dB / 0.899** on 3 views never trained |
| all-views PSNR / SSIM (in-sample) | 30.51 dB / 0.909 |
| mesh | **none** - gs3d has no mesher |

Held-out PSNR/SSIM are a **photometric proxy**, not a geometry measurement. A splat cannot be ranked
against the P1 mesh on a surface metric, so **P1 remains the deliverable**.

## Pull-request map

| PR | scope |
|---|---|
| #29 | Phase 1a: object-centric foundation - config, ingest, export, CLI |
| #30 | benchmark harness: protocol, snapshots, leak checks |
| #31 | P1 object pipeline: detect, segment, cameras, reconstruction, isolation, export |
| #32 | P1 Ignatius baseline and proxy measurements (20 views) |
| #34 | iteration 2: 360 deg coverage and the watertight 66-view mesh |
| #36 | P3: gs3d Gaussian-splatting spike on the 4 GB card |
| **#38** | **this PR**: final results, dataset feasibility and deliverable postprocess (closes #37) |

## Reproduce

### Install

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip wheel
.\.venv\Scripts\pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip install -e ".[ai,sfm]"
# COLMAP 4.2.1 under tools\colmap (see README.md)
.\.venv\Scripts\python scripts\fetch_weights.py
```

The CPU-only path (`pip install -e ".[dev]"`) runs ingest, detection/identity on CPU, export and all
tests; SfM and dense reconstruction need COLMAP. Full install notes are in `README.md`.

### Pipeline

```powershell
# 20-view baseline
.\.venv\Scripts\obj3d run --input datasets\ignatius --prompt "gilded statue" `
  --output output\iter1c_tune --force all

# 66-view result: every fourth frame of the 263-frame capture, selected into datasets\ignatius66\images
.\.venv\Scripts\obj3d run --input datasets\ignatius66\images --prompt "statue" `
  --profile coverage66_exhaustive --output output\iter2_coverage --force all
```

`coverage66_exhaustive` is the published equivalent of the `ignatius66_exhaustive` profile used for
the recorded iteration-2 run. The stage-by-stage commands are in
`benchmarks/results/iter2_coverage_watertight.md`; SfM (exhaustive matching) dominates the runtime.

### Postprocess

```powershell
python scripts\postprocess_texture_smooth.py `
  --input output\final\object_pipeline.glb `
  --output output\final\object.glb `
  --texture-out output\final\object_texture_smooth.png `
  --smooth-iterations 2 --lamb 0.3
```

### Benchmarks

```powershell
python -m benchmarks.run selfcheck
python benchmarks\results\iter1_p1_ignatius_measure.py    # needs the 20-view artefacts
python benchmarks\results\iter2_coverage_measure.py        # needs the 66-view artefacts
```

The measurement scripts read the delivered artefacts; they do not re-run the pipeline. The P3 spike is
reproduced with the two commands in `benchmarks/results/gs3d_spike_2500.md`.

## Known limitations

- **No ground truth.** Ignatius has no reference mesh; Chamfer, F-score, completeness and normal
  consistency are `N/A`. Nothing here says the statue is the right shape.
- **In-sample.** All 20 and all 66 views were used; no held-out split was applied to the P1 metrics, so
  the harness leak checks were not run for these cells.
- **Contamination is contested.** The 66-view `2.06 %` is a visibility-filtered pipeline proxy; the
  independent projection proxies give 7.87-15.71 %. Neither is ground truth.
- **No renderer.** Masked PSNR/SSIM/LPIPS and rendered silhouette IoU are unavailable for the mesh.
  The only PSNR/SSIM numbers are P3's photometric proxies on 3 held-out views.
- **Pedestal retained.** The 66-view plane test found 12.7 % support, below the 15 % threshold, so the
  base is still attached.
- **Underside inferred.** The 203 hole-fill faces close a surface no camera observed; they are a
  topological convenience, not measured geometry.
- **Texture gaps inferred.** The display GLB fills black atlas texels with the nearest observed colour.
  That is extrapolation, not recovered texture, and the smoothing moves vertices slightly.
- **Scale is arbitrary.** Units are unscaled SfM units; no metric scale or unit conversion is claimed.
- **Watertight means welded.** The GLB duplicates vertices at UV seams, so `is_watertight` on the file
  as loaded is `False`; it is `True` after position welding.
- **The user's scene is still absent.** The pipeline was validated on Ignatius. The user's own capture
  has not been run, and no output for it exists in this repository.

## Evidence index

| file | contents |
|---|---|
| `benchmarks/results/iter1_p1_ignatius.json` / `.md` | 20-view topology, isolation proxies, cameras, performance |
| `benchmarks/results/iter2_coverage_watertight.json` / `.md` | 66-view topology, contested contamination, cameras, performance |
| `benchmarks/results/gs3d_spike_2500.json` / `.md` | P3 Gaussians, VRAM, runtime, held-out PSNR/SSIM |
| `docs/POSTPROCESS.md` | exact display-GLB operation and its limits |
| `docs/DATASETS.md` | Kaggle Egyptian and Indian-lamps feasibility |
| `docs/ARCHITECTURE.md` | contracts, stage behaviour and watertight semantics |