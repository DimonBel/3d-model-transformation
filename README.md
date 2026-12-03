# 3d-model-transformation

Object-centric 3D reconstruction: one folder of photos of a place plus one target object (text
description, category or manual box) produces **one isolated, textured 3D object** at
`output/final/object.glb` (plus `.obj` + `.mtl`, `.ply`, `metadata.json`, `evaluation.json`).
Nothing from the surroundings may remain: no ground plane, no background, no other objects.

This repository is the implementation. The design is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Status

The full P1 pipeline is implemented and tested end to end:

| Stage | CLI | What it does |
|---|---|---|
| 1 | `ingest` | validate photos, EXIF orientation, focal priors, duplicates, blur/exposure quality |
| 2 | `detect` | open-vocabulary boxes in original pixels; text, category or `--select image.jpg:x0,y0,x1,y1` |
| 3 | `identity` | same physical instance? DINOv2 appearance + SIFT matches to the confirmed seed |
| 4 | `segment` | SAM 2.1 masks in original pixels + mask QA (`masks.json`); `--changed-only` repair wave |
| 5 | `preprocess` | held-out exclusion, view filtering, overlap proxy, `datasets/viewset.json` |
| 6 | `cameras` | COLMAP SfM on the **original** images; registration report with failure reasons |
| 3b | `identity-recheck` | re-decide identity from shared COLMAP tracks; never re-runs SfM |
| 8 | `reconstruct` | photogrammetry backend: sparse/dense stereo, Poisson mesh, texture |
| 9 | `isolate` | mask support + rasterised z-buffer visibility + ground plane + component support |
| 10 | `export` | GLB, OBJ+MTL, PLY, `metadata.json`, `evaluation.json`, `stats.json` |

No stage fakes a result: a missing prerequisite exits 3 with the command to run next. Every stage is
runnable alone, cached by config hash and resumable, and writes its own `stats.json` (runtime, peak
RAM/VRAM).

COLMAP 4.2.1 (`tools/colmap/bin/colmap.exe`) + `pycolmap==4.2.1` drive SfM and dense stereo; the
backend interface is frozen at contract **1.2.0** (`src/obj3d/reconstruction/base.py`) and the
photogrammetry backend registers itself through `obj3d.reconstruction.load_backends()`.

Models (Apache-2.0, downloaded once into `weights/`, loaded offline):

```powershell
& .\.venv\Scripts\python scripts\fetch_weights.py
# 918 MB into weights/: Grounding DINO tiny + SAM 2.1 small + DINOv2 small
```

## Install (Windows, no admin, no CUDA toolkit needed)

```powershell
# 1. Python 3.12.10 per-user (cp312 wheels exist for pycolmap/onnxruntime)
#    https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe
#    /quiet InstallAllUsers=0 PrependPath=0 Include_launcher=0 Include_test=0
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip wheel

# 2. CUDA PyTorch (driver only; the wheel carries the CUDA runtime)
.\.venv\Scripts\pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126

# 3. package + AI + SfM deps
.\.venv\Scripts\pip install -e ".[ai,sfm]"

# 4. COLMAP 4.2.1 (CUDA build, 395 MB) -> tools/colmap
curl.exe -L -o tools\colmap.zip https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip
Expand-Archive tools\colmap.zip -DestinationPath tools\colmap -Force
# then point the pipeline at it in configs/local.yaml (gitignored):
#   cameras:
#     binaries:
#       colmap: tools/colmap/bin/colmap.exe
```

`requirements-lock.txt` is a reference lock produced on Windows 10 with CPython 3.12.10 in a clean
venv (`pip freeze`; base + `[dev]`, no torch or COLMAP). It is a known-good starting point, not the
only supported set. The editable `obj3d` line is intentionally absent; install the package itself
with `pip install -e ".[dev]"`.

`obj3d` is on PATH inside the venv: `.\.venv\Scripts\obj3d.exe`. The CPU-only path
(`pip install -e ".[dev]"` without torch or COLMAP) runs ingest, detection/identity on CPU, export and
all tests; SfM and dense reconstruction need COLMAP.

## Use

```powershell
# environment report: Python, torch/CUDA, COLMAP + mask flags, disk, RAM/VRAM
.\.venv\Scripts\obj3d doctor --json

# stage 1: validate photos -> output/datasets/{manifest,index}.json
.\.venv\Scripts\obj3d ingest --input datasets/<scene>

# stages 2-5: boxes -> identity -> masks -> view set (no cameras needed)
.\.venv\Scripts\obj3d detect --prompt "gilded statue"
.\.venv\Scripts\obj3d identity
.\.venv\Scripts\obj3d segment
.\.venv\Scripts\obj3d preprocess

# manual seed when the open-vocabulary detector misses the object
.\.venv\Scripts\obj3d detect --select "IMG_0042.jpg:812,340,1460,1010"

# stages 6-10: SfM -> recheck -> repair masks -> backend -> isolate -> export
.\.venv\Scripts\obj3d cameras
.\.venv\Scripts\obj3d identity-recheck
.\.venv\Scripts\obj3d segment --changed-only
.\.venv\Scripts\obj3d reconstruct --backend photogrammetry
.\.venv\Scripts\obj3d isolate
.\.venv\Scripts\obj3d export --from-reconstruction

# or the whole chain; --from/--to selects a range, --force <stage> recomputes one stage
.\.venv\Scripts\obj3d run --input datasets/<scene> --prompt "gilded statue"

# export an arbitrary mesh (no reconstruction run)
.\.venv\Scripts\obj3d export --mesh path\to\mesh.ply
```

Exit codes: `0` ok, `2` usage/config error, `3` stage failed or a prerequisite is missing, `4`
environment problem, `5` needs user confirmation.

## Output

```
output/
  datasets/       manifest.json, index.json, viewset.json
  detections/     detections.json, selection.json, identity.json
  masks/          masks/<image>.png (255 = object), masks.json
  cameras/        camera_models.json, report.json, sparse/
  reconstructions/photogrammetry/  mesh.ply, textured.obj+mtl+png, isolated_*
  isolate/        report.json
  final/          object.glb, object.obj+mtl+png, object.ply, object_closed.ply,
                  metadata.json, evaluation.json
  logs/           JSONL structured logs
```

`metadata.json` records the method, contract version, config hash, scale/units, source images and
warnings (for example a pre-isolation mesh or a geometry-only export). Exported geometry is centred
at the origin; metric scale is kept when it is known, otherwise reported as unscaled.

## Layout

```
src/obj3d/            cli, config, context, contracts, errors, io, profiling
src/obj3d/ingest/     manifest, EXIF, duplicates, quality
src/obj3d/detect/     boxes, selection, identity (appearance + local features + recheck)
src/obj3d/segment/    SAM 2 masks, QA, absent views
src/obj3d/preprocess/ viewset, held-out exclusion, overlap
src/obj3d/cameras/    COLMAP SfM, camera models, report
src/obj3d/reconstruction/  base.py contract + backends/photogrammetry
src/obj3d/isolate/    mask support, visibility, plane, components, up axis
src/obj3d/export/     GLB / OBJ+MTL / PLY, metadata, evaluation
configs/              default.yaml + profiles/{cpu_light,gpu_standard,gpu_high,coverage66*}.yaml
tests/                unit and integration tests on synthetic fixtures (offline)
scripts/              fetch_weights.py, mesh_report.py, alt_mesh.py
tools/                COLMAP and other binaries (gitignored)
output/               all stage artefacts (gitignored)
datasets/             test data (gitignored)
```

## Config

Resolution order: `configs/default.yaml` -> `configs/profiles/<profile>.yaml` -> `configs/local.yaml`
(optional, machine paths) -> CLI flags. Every run records `config_hash`. Stages are cached by
(config subtree + upstream keys + input hashes) and re-run only when something actually changed;
`--force <stage>` overrides. See `docs/ARCHITECTURE.md` sections 5-7.

## Tests

```powershell
.\.venv\Scripts\python -m pytest -q
```

Tests are synthetic and offline: generated JPEG fixtures (with EXIF orientation), a generated
textured cube, and a reconstruction backend exercised on synthetic cameras and depth maps. No model
weights and no network are needed. GPU and weights tests are marked and skipped when unavailable.

## Licences / data

P1 weights are Apache-2.0 (Grounding DINO tiny, SAM 2.1 small, DINOv2 small). Hunyuan3D-2.1 is
territory-restricted (not usable in the EU/UK/South Korea) and is P4 only. Third-party datasets stay
out of git (`datasets/*`, except the provenance README); user photos in `data/` are read-only. This
project is MIT-licensed (see `LICENSE`).

## Watertight output and the verification artefact

`output/final/object.glb` keeps one vertex per UV/normal corner, so a viewer's `is_watertight`
can be `false` on a closed surface. Export measures topology on position-welded geometry
(`geometry.watertight`, `boundary_edges`, `euler`) and writes `object_closed.ply`, a geometry-only,
welded PLY: load that file to verify watertightness independently of texturing seams.

`isolate.hole_fill` (off by default) can close boundary loops with an inferred centroid fan. Those
faces are labelled `inferred: true` in `isolate/report.json` and `metadata.json`; they are not
measured geometry. See `configs/profiles/coverage66_exhaustive.yaml` for the reported 66-view run
and `docs/ARCHITECTURE.md` ("Watertight semantics").
