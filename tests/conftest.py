"""Shared pytest fixtures: synthetic, offline, deterministic.

Nothing here touches the network or the user's photo folders. The 3-image dataset is generated
with a real EXIF Orientation tag (6 = rotate 90 CW) so the ingest code path is exercised for real,
and the cube has a UV-mapped texture so the GLB round-trip checks something meaningful.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


def _write_jpeg_with_orientation(path: Path, width: int, height: int, orientation: int, seed: int) -> None:
    """Write a JPEG whose pixels are ``width x height`` and whose EXIF says ``orientation``."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    # Structured content so pHash/Laplacian see something (noise alone is unrealistic).
    yy, xx = np.mgrid[0:height, 0:width]
    base = (0.35 + 0.3 * np.sin(xx / 24.0) * np.cos(yy / 31.0) + 0.05 * rng.standard_normal((height, width)))
    rgb = np.clip(np.stack([base, base * 0.8 + 0.1, base[::-1] * 0.9], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(rgb, mode="RGB")
    exif = Image.Exif()
    exif[0x0112] = orientation                      # Orientation
    exif[0x010F] = "obj3d"                          # Make
    exif[0x0110] = "fixture"                        # Model
    image.save(path, format="JPEG", quality=90, exif=exif)


@pytest.fixture()
def tiny_dataset(tmp_path: Path) -> Path:
    """Four real files: two views, one near-duplicate, one unreadable.

    Images are 1024x768 so the default ``ingest.min_short_side`` (640) accepts them, and one
    carries EXIF orientation 6 so the orientation rule is exercised for real.
    """
    root = tmp_path / "tiny_scene"
    (root / "images").mkdir(parents=True)
    # orientation 6 means "rotate 90 CW to display", so the displayed size swaps to 768x1024.
    _write_jpeg_with_orientation(root / "images" / "IMG_0001.jpg", 1024, 768, 6, seed=1)
    _write_jpeg_with_orientation(root / "images" / "IMG_0002.jpg", 1024, 768, 1, seed=2)
    # near-duplicate of IMG_0001 (same generator/seed -> identical pixels)
    _write_jpeg_with_orientation(root / "images" / "IMG_0003.jpg", 1024, 768, 6, seed=1)
    # a non-image file that must be ignored, and an unreadable "image" that must be rejected
    (root / "images" / "notes.txt").write_text("ignore me", encoding="utf-8")
    (root / "images" / "broken.jpg").write_bytes(b"not a jpeg")
    return root


@pytest.fixture()
def textured_cube() -> "trimesh.Trimesh":
    """A 2x2x2 cube with UVs and an 8x8 texture: the export contract's smallest real object."""
    import trimesh
    from PIL import Image

    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    # Planar UVs are enough to prove the exporter keeps a UV set end to end.
    uv = (mesh.vertices[:, :2] + 1.0) / 2.0
    texture = np.zeros((8, 8, 3), dtype=np.uint8)
    texture[:, :4] = (200, 40, 40)
    texture[:, 4:] = (40, 40, 200)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(texture, mode="RGB"))
    return mesh


@pytest.fixture()
def cube_ply(tmp_path: Path, textured_cube) -> Path:
    path = tmp_path / "cube.ply"
    path.write_bytes(textured_cube.export(file_type="ply"))
    return path


@pytest.fixture()
def cube_obj(tmp_path: Path, textured_cube) -> Path:
    """Textured OBJ+MTL+PNG — the shape COLMAP's ``mesh_texturer`` produces (and the realistic P1
    input). trimesh writes ``material.mtl`` + ``material_0.png`` next to it."""
    path = tmp_path / "cube.obj"
    textured_cube.export(str(path))
    assert (tmp_path / "material_0.png").is_file()
    return path


@pytest.fixture()
def output_dir(tmp_path: Path) -> Path:
    path = tmp_path / "output"
    path.mkdir()
    return path


@pytest.fixture()
def base_config(tmp_path: Path):
    """A Config object with the repository defaults, no local overlay."""
    from obj3d.config import load_config

    return load_config(use_local=False)


@pytest.fixture()
def ctx_factory(tmp_path: Path):
    from obj3d.config import load_config
    from obj3d.context import RunContext

    def _make(*, output: Path | None = None, data: Path | None = None, overrides=None, excluded=()):
        cfg = load_config(use_local=False, overrides=overrides or None)
        return RunContext.create(
            cfg,
            output_root=output or (tmp_path / "output"),
            data_dir=data,
            exclude_views=excluded,
        )

    return _make


@pytest.fixture()
def jsonl_events(tmp_path: Path):
    """Read back the JSONL log lines written under output/logs/."""

    def _read(output_root: Path) -> list[dict]:
        events: list[dict] = []
        for path in sorted((output_root / "logs").glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    events.append(json.loads(line))
        return events

    return _read
