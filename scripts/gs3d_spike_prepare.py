"""Prepare a self-contained COLMAP scene for the gs3d P3 spike.

Why this exists
---------------
The thesis trainer (``3d_gaussian/gs3d``) only accepts **undistorted PINHOLE** cameras
(``gs3d/colmap_io.py`` raises on OPENCV) and expects ``<scene>/images`` + ``<scene>/sparse`` +
``<scene>/masks``. obj3d's camera stage leaves a COLMAP **OPENCV** model with *zero* distortion
coefficients, so we run COLMAP's own ``image_undistorter`` once and import the obj3d SAM2 masks
through gs3d's own importer. Nothing here touches the GPU.

Every default below is repository-relative and can be overridden; nothing under ``output/`` is
committed.

Run with the gs3d venv, not the obj3d venv (it imports ``gs3d`` to verify the result)::

    third_party\\UTM_Thesis\\.venv-gs3d\\Scripts\\python.exe scripts\\gs3d_spike_prepare.py

Outputs (all under ``output/``)::

    output/reconstructions/gaussian/gs3d_spike/
      scene/images/           20 undistorted JPEGs (copies, 1920x1080)
      scene/sparse/           COLMAP PINHOLE model written by image_undistorter
      scene/masks/            obj3d SAM2 masks, resized to the undistorted images
      scene/masks_report.csv  foreground fraction per view
      scene/masks_preview.jpg gs3d's QC sheet (background tinted red)
      ready.json              what was built, from what, with which versions
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CAMERA_MODEL = REPO_ROOT / "output" / "iter1c_tune" / "cameras" / "sparse" / "0"
DEFAULT_IMAGES = REPO_ROOT / "datasets" / "ignatius" / "images"
DEFAULT_MASKS = REPO_ROOT / "output" / "iter1c_tune" / "masks"
DEFAULT_SCENE = REPO_ROOT / "output" / "reconstructions" / "gaussian" / "gs3d_spike" / "ignatius20"
COLMAP = REPO_ROOT / "tools" / "colmap" / "bin" / "colmap.exe"


def _run(cmd: list[str], log: Path | None = None) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(out, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{out[-4000:]}")
    return out


def _count_jpgs(d: Path) -> int:
    return sum(1 for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def _native_size(d: Path) -> tuple[int, int]:
    from PIL import Image

    first = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[0]
    with Image.open(first) as im:
        return im.size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera-model", default=str(DEFAULT_CAMERA_MODEL))
    ap.add_argument("--images", default=str(DEFAULT_IMAGES))
    ap.add_argument("--masks", default=str(DEFAULT_MASKS))
    ap.add_argument("--scene", default=str(DEFAULT_SCENE))
    ap.add_argument("--max-image-size", type=int, default=1920,
                    help="image_undistorter target long side (1920 keeps the masks pixel-aligned)")
    ap.add_argument("--expect-images", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="recreate the scene directory")
    args = ap.parse_args(argv)

    try:
        import gs3d  # noqa: F401  (must be the gs3d venv)
        from gs3d.colmap_io import read_model
        from gs3d.dataset import load_colmap_scene
        from gs3d.masks import import_masks
        from gs3d.trainer import resolve_backend, select_device
    except ImportError:
        print("ERROR: run this with the gs3d venv python:\n"
              r"  third_party\UTM_Thesis\.venv-gs3d\Scripts\python.exe scripts\gs3d_spike_prepare.py",
              file=sys.stderr)
        return 2

    cam_model, images, masks = Path(args.camera_model), Path(args.images), Path(args.masks)
    scene = Path(args.scene)
    for p, what in ((cam_model / "cameras.bin", "COLMAP camera model"),
                    (images, "source images"), (masks, "obj3d masks")):
        if not p.exists():
            print(f"ERROR: {what} not found: {p}", file=sys.stderr)
            return 2

    n_src = _count_jpgs(images)
    if n_src < args.expect_images:
        print(f"ERROR: {images} has {n_src} images, expected >= {args.expect_images}", file=sys.stderr)
        return 2

    if scene.exists():
        if not args.force:
            print(f"ERROR: {scene} exists; pass --force to recreate", file=sys.stderr)
            return 2
        shutil.rmtree(scene)
    scene.mkdir(parents=True)

    # 1) COLMAP image_undistorter: OPENCV -> PINHOLE, images copied as well (no symlinks, so the
    #    scene stays valid if the source folder moves). CPU-only.
    cmd = [str(COLMAP), "image_undistorter",
           "--image_path", str(images),
           "--input_path", str(cam_model),
           "--output_path", str(scene),
           "--output_type", "COLMAP",
           "--max_image_size", str(args.max_image_size)]
    print("[prepare] " + " ".join(cmd))
    _run(cmd, log=scene.parent / "colmap_undistort.log")

    n_undist = _count_jpgs(scene / "images")
    if n_undist != args.expect_images:
        print(f"ERROR: image_undistorter wrote {n_undist} images, expected {args.expect_images}",
              file=sys.stderr)
        return 1

    # 2) Masks via gs3d's own importer (flat <stem>.png, nearest resize, >=128 -> 255).
    mask_stats = import_masks(scene, masks, verbose=True)

    # 3) Verify with the exact loader the trainer uses.
    s = load_colmap_scene(scene, max_side=480, test_every=8, load_images=True, masks_dir="masks")
    extent = s.extent
    cams = s.all_cameras
    cam0 = cams[0]
    sparse_dir = scene / "sparse" / "0" if (scene / "sparse" / "0").exists() else scene / "sparse"
    colmap_cams, _, _ = read_model(sparse_dir)
    models = {c.model for c in colmap_cams.values()}
    if models != {"PINHOLE"}:
        print(f"ERROR: expected PINHOLE cameras, found {sorted(models)}", file=sys.stderr)
        return 1
    mask_fracs = [float(c.mask.float().mean()) for c in cams if c.mask is not None]

    # 4) Device policy, measured on the installed code (no training, no step).
    dev_auto, dev_cuda = select_device("auto"), select_device("cuda")
    backend = resolve_backend("auto")
    import importlib.metadata as md

    import torch
    gpu = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
           "cuda_available": torch.cuda.is_available(),
           "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "free_mb_mem_get_info": round(torch.cuda.mem_get_info()[0] / 2**20, 1) if torch.cuda.is_available() else None}

    commit = _run(["git", "-C", str(REPO_ROOT / "third_party" / "UTM_Thesis"),
                   "rev-parse", "HEAD"]).strip()

    ready = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "purpose": "gs3d P3 spike scene: 20 contiguous Ignatius views, undistorted, masks from obj3d",
        "scene": str(scene),
        "sources": {
            "camera_model": str(cam_model),
            "images": str(images),
            "masks": str(masks),
            "mask_producer": "obj3d segment stage, SAM 2.1 hiera-small (output/iter1c_tune/masks/masks.json)",
            "colmap": str(COLMAP),
            "undistort_max_image_size": args.max_image_size,
        },
        "gs3d": {
            "commit": commit,
            "version": md.version("gs3d"),
            "install": "editable: pip install -e third_party/UTM_Thesis/3d_gaussian",
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "executable": sys.executable,
            "venv": str(Path(sys.executable).parent.parent),
        },
        "versions": {name: md.version(name) for name in
                     ("torch", "numpy", "scipy", "opencv-python-headless", "pillow", "plyfile", "pyyaml", "tqdm")},
        "scene_check": {
            "cameras": len(cams),
            "train_views": len(s.train),
            "test_views": len(s.test),
            "camera_model": ",".join(sorted(models)),
            "camera_size": [cam0.width, cam0.height],
            "image_size_native": list(_native_size(scene / "images")),
            "points3d": int(len(s.points)),
            "extent": round(float(extent), 4),
            "masks": mask_stats["masks"],
            "mask_foreground_mean": round(sum(mask_fracs) / max(1, len(mask_fracs)), 4),
        },
        "device_policy": {
            "select_device('auto')": str(dev_auto),
            "select_device('cuda')": str(dev_cuda),
            "resolve_backend('auto')": backend,
            "note": "select_device('auto') ignores CUDA (gs3d/trainer.py:24-27) -> train.device: cuda is required",
        },
        "gpu_at_prepare": gpu,
        "next_command": (
            "third_party\\UTM_Thesis\\.venv-gs3d\\Scripts\\python.exe scripts\\gs3d_spike_run.py "
            f"--config configs/spikes/gs3d_spike.yaml --scene {scene} --run spike_2500"
        ),
    }
    (scene.parent / "ready.json").write_text(json.dumps(ready, indent=2), encoding="utf-8")

    print(f"[prepare] scene OK: {len(cams)} cameras, {len(s.points)} points, extent {extent:.3f}")
    print(f"[prepare] train/test views: {len(s.train)}/{len(s.test)}; masks mean foreground "
          f"{sum(mask_fracs) / max(1, len(mask_fracs)):.3f}")
    print(f"[prepare] select_device('auto')={dev_auto}  select_device('cuda')={dev_cuda}  "
          f"backend={backend}")
    print(f"[prepare] wrote {scene.parent / 'ready.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
