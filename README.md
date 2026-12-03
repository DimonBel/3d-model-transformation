# 3d-model-transformation

Object-centric 3D reconstruction: one folder of photos of a place plus one target object (text
description, category or manual box) produces **one isolated, textured 3D object** at
`output/final/object.glb` (plus `.obj` + `.mtl`, `.ply`, `metadata.json`, `evaluation.json`).
Nothing from the surroundings may remain: no ground plane, no background, no other objects.

This repository is the implementation. The design is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Status

Phase 1a foundation is implemented and tested: configuration and profiles, stage caching, profiling,
`index.json`, **ingest**, **export** (GLB / OBJ+MTL / PLY + metadata + evaluation) and the CLI.

Stages `detect`, `segment`, `cameras`, `reconstruct` and `isolate` are the next milestones. Until they
land, those commands exit with code 3 and an explicit "not implemented" message. They never fake a
result.

## Install (Windows, no admin required)

```powershell
# 1. Python 3.12 per-user (cp312 wheels are needed for pycolmap/onnxruntime)
#    https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe
#    /quiet InstallAllUsers=0 PrependPath=0 Include_launcher=0 Include_test=0
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip wheel

# 2. CUDA PyTorch (the wheel carries the CUDA runtime; a driver is enough)
.\.venv\Scripts\pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126

# 3. package + base deps
.\.venv\Scripts\pip install -e ".[ai]"

# 4. COLMAP 4.2.1 (CUDA build) into tools/colmap
curl.exe -L -o tools\colmap.zip https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip
Expand-Archive tools\colmap.zip -DestinationPath tools\colmap -Force
# point configs/local.yaml at tools/colmap/bin/colmap.exe
```

`requirements-lock.txt` is a reference lock produced on Windows 10 with CPython 3.12.10 in a
clean venv (`pip freeze`; base + `[dev]`, no torch or COLMAP). It is a known-good starting
point, not the only supported set. The editable `obj3d` line is intentionally absent; install
the package itself with `pip install -e ".[dev]"`.

## Use

```powershell
# environment report: Python, torch/CUDA, COLMAP, disk, RAM/VRAM
.\.venv\Scripts\obj3d doctor --json

# stage 1: validate photos, EXIF, duplicates, quality
.\.venv\Scripts\obj3d ingest --config configs/default.yaml --profile gpu_standard --input datasets/scene --limit 5

# export a mesh to GLB + OBJ/MTL + PLY + metadata + evaluation
.\.venv\Scripts\obj3d export --config configs/default.yaml --mesh path\to\mesh.ply
```

Exit codes: `0` ok, `2` usage/config error, `3` stage failed or not implemented, `4` environment
problem, `5` needs user confirmation.

## Layout

```
src/obj3d/            cli, config, context, contracts, io, profiling, ingest, export
src/obj3d/reconstruction/base.py   backend contract
configs/              default.yaml + profiles/{cpu_light,gpu_standard,gpu_high}.yaml
tests/                unit and integration tests on synthetic fixtures (offline)
tools/                COLMAP and other binaries (gitignored)
output/               all stage artefacts (gitignored)
datasets/             test data (gitignored)
```

## Tests

```powershell
.\.venv\Scripts\python -m pytest -q
```

Tests are synthetic and offline: a generated 3-image JPEG fixture with EXIF orientation and a
generated textured cube. No model weights and no network are needed.

## Licence

Code: MIT, see [`LICENSE`](LICENSE). Third-party models and datasets keep their own licences.