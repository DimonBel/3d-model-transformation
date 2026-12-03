"""Contract 1.2.0: ``ReconstructionInput.sparse_model_dir`` is imported and validated.

The accepted case runs the CPU fallback (no dense CUDA needed) and asserts that the
model's points/tracks are used, not mask-seed triangulation. The mismatch cases
fail before any COLMAP command, so they cannot silently mix a model with views
from a different frame or dataset.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from synthetic import make_input, make_scene

from obj3d.reconstruction.backends.photogrammetry import PhotogrammetryBackend
from obj3d.reconstruction.base import ReconstructionError

_CPU_CONFIG = {
    "preset": "4gb_safe",
    "dense": {"enabled": False},
    "mesh": {"method": "auto"},
}


def _copy_model(scene, tmp_path: Path) -> Path:
    target = tmp_path / "model_copy"
    shutil.copytree(scene.model_dir, target)
    return target


def _rewrite_image_headers(model_dir: Path, mutate: Callable[[list[str]], list[str]]) -> None:
    """Apply ``mutate`` to every images.txt header, leaving POINTS2D lines alone."""
    path = model_dir / "images.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        tokens = line.split()
        if tokens and not line.lstrip().startswith("#") and len(tokens) >= 10:
            out.append(" ".join(mutate(tokens)))
            index += 1
            if index < len(lines):
                out.append(lines[index])  # POINTS2D line
                index += 1
            continue
        out.append(line)
        index += 1
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def test_input_sparse_model_accepted(tmp_path: Path, colmap_binary: Path) -> None:
    scene = make_scene(tmp_path / "scene", views=4, width=240, height=180)
    inp = make_input(
        scene,
        tmp_path / "run" / "work",
        config=_CPU_CONFIG,
        sparse_model_dir=scene.model_dir,
    )

    result = PhotogrammetryBackend().run(inp)

    assert result.success is True
    metadata = result.metadata
    assert metadata["sparse_source"] == "input"
    assert metadata["sparse_source_detail"].startswith("input:")
    assert metadata["input_sparse_model_dir"] == str(scene.model_dir)
    assert metadata["seed_source"] is None
    assert metadata["sparse_points"] >= 10
    assert metadata["views_with_sparse_points"] == list(range(len(scene.views)))
    assert result.stats.num_points > 0
    assert result.mesh_path is not None and result.mesh_path.is_file()
    assert result.stats.num_faces > 0
    result.validate()


def test_input_sparse_model_name_mismatch_fails(
    tmp_path: Path, colmap_binary: Path
) -> None:
    scene = make_scene(tmp_path / "scene", views=3, width=240, height=180)
    bad_model = _copy_model(scene, tmp_path)
    _rewrite_image_headers(bad_model, lambda tokens: [*tokens[:9], f"renamed_{tokens[9]}"])
    inp = make_input(
        scene,
        tmp_path / "run" / "work",
        config=_CPU_CONFIG,
        sparse_model_dir=bad_model,
    )

    with pytest.raises(ReconstructionError, match="missing from the model"):
        PhotogrammetryBackend().run(inp)


def test_input_sparse_model_pose_mismatch_fails(
    tmp_path: Path, colmap_binary: Path
) -> None:
    scene = make_scene(tmp_path / "scene", views=3, width=240, height=180)
    bad_model = _copy_model(scene, tmp_path)
    _rewrite_image_headers(
        bad_model,
        lambda tokens: [*tokens[:5], f"{float(tokens[5]) + 1.0:.12g}", *tokens[6:]],
    )
    inp = make_input(
        scene,
        tmp_path / "run" / "work",
        config=_CPU_CONFIG,
        sparse_model_dir=bad_model,
    )

    with pytest.raises(ReconstructionError, match="pose mismatch"):
        PhotogrammetryBackend().run(inp)
