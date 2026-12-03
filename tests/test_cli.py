"""CLI behaviour: honest exit codes, doctor report, no fake successes."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from obj3d.cli import app

runner = CliRunner()


def _json_from(output: str) -> dict:
    start = output.index("{")
    return json.loads(output[start:])


def test_doctor_reports_environment_and_exits_zero(tmp_path) -> None:
    result = runner.invoke(app, ["doctor", "--json", "--output", str(tmp_path / "output")])
    assert result.exit_code == 0, result.output
    report = _json_from(result.output)
    names = {check["name"]: check for check in report["checks"]}
    assert names["python"]["version"] == platform.python_version()
    # `doctor` reports the truth: actions/setup-python is not a venv, so the test must not
    # require one. Assert the value equals the interpreter state instead of pinning it.
    in_venv = names["python"]["in_venv"]
    assert isinstance(in_venv, bool)
    assert in_venv == (sys.prefix != sys.base_prefix)
    for module in ("numpy", "scipy", "cv2", "PIL", "trimesh", "pygltflib", "psutil", "yaml"):
        assert names[module]["status"] == "ok", module
    assert "torch" in names
    if "version" in names["torch"]:
        assert names["torch"]["version"].startswith("2.9.1")
        assert names["torch"]["cuda_available"] is True
        assert names["torch"]["vram_mb"] > 3500
    assert "colmap" in names
    assert "mask_flags" in names["colmap"]
    assert names["disk"]["free_gb"] > 0
    assert (tmp_path / "output" / "doctor.json").is_file()


def test_doctor_colmap_reports_real_mask_flags(tmp_path) -> None:
    result = runner.invoke(app, ["doctor", "--json", "--output", str(tmp_path / "output")])
    report = _json_from(result.output)
    colmap = next(c for c in report["checks"] if c["name"] == "colmap")
    if colmap["status"] != "ok":
        pytest.skip(f"COLMAP not installed here: {colmap.get('error')}")
    assert "4.2.1" in (colmap["version_line"] or "")
    flags = colmap["mask_flags"]
    assert flags["feature_extractor.ImageReader.mask_path"] is True
    assert flags["stereo_fusion.mask_path"] is True
    assert flags["mesh_texturer.present"] is True
    assert flags["patch_match_stereo.present"] is True
    assert any("mask_path" in line for line in colmap["mask_flag_lines"])


def test_isolate_without_inputs_exits_three(tmp_path: Path) -> None:
    """Every stage is implemented now; a missing prerequisite is still an honest exit 3."""
    result = runner.invoke(app, ["isolate", "--output", str(tmp_path / "output")])
    assert result.exit_code == 3, result.output
    assert "run `obj3d ingest` first" in result.output


def test_detect_cli_needs_a_target_and_exits_two() -> None:
    result = runner.invoke(app, ["detect"])
    assert result.exit_code == 2, result.output
    assert "prompt" in result.output.lower()


def test_ingest_via_cli(tiny_dataset, tmp_path) -> None:
    result = runner.invoke(
        app,
        ["ingest", "--input", str(tiny_dataset), "--output", str(tmp_path / "output")],
    )
    assert result.exit_code == 0, result.output
    index = json.loads((tmp_path / "output" / "datasets" / "index.json").read_text(encoding="utf-8"))
    assert index["view_count"] == 3
    assert "ingest: ok" in result.output


def test_export_via_cli(cube_ply, tmp_path) -> None:
    result = runner.invoke(
        app, ["export", "--mesh", str(cube_ply), "--output", str(tmp_path / "output")]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "output" / "final" / "object.glb").is_file()


def test_export_via_cli_prints_the_untextured_warning(cube_ply, tmp_path) -> None:
    result = runner.invoke(
        app, ["export", "--mesh", str(cube_ply), "--output", str(tmp_path / "output")]
    )
    assert result.exit_code == 0, result.output
    assert "warning: mesh has no texture; output is geometry only" in result.output


def _write_index(output: Path, names: dict[str, str]) -> None:
    """A 3-view index whose image paths are deliberately unreadable (sentinel paths)."""
    from obj3d.io.index import Index

    Index.build(
        "scene",
        [
            (name, path, 640, 480, f"sha-{name}", None)
            for name, path in names.items()
        ],
    ).save(output / "datasets" / "index.json")


def test_export_honours_a_held_out_views_file(cube_ply, tmp_path) -> None:
    """F2: the held-out view is in neither ``views_used`` nor ``source_images``.

    ``B.jpg`` points at a path that does not exist, so the test also proves export never opens
    an excluded image.
    """
    output = tmp_path / "output"
    _write_index(
        output,
        {
            "A.jpg": "missing/A.jpg",
            "B.jpg": "sentinel/DO_NOT_READ.jpg",
            "C.jpg": "missing/C.jpg",
        },
    )
    views = tmp_path / "heldout.txt"
    views.write_text("B.jpg\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "export",
            "--mesh",
            str(cube_ply),
            "--output",
            str(output),
            "--views-file",
            str(views),
        ],
    )
    assert result.exit_code == 0, result.output
    stats = json.loads((output / "final" / "stats.json").read_text(encoding="utf-8"))
    assert stats["views_used"] == ["A.jpg", "C.jpg"]
    assert stats["views_excluded"] == ["B.jpg"]
    metadata = json.loads((output / "final" / "metadata.json").read_text(encoding="utf-8"))
    assert [row["name"] for row in metadata["source_images"]] == ["A.jpg", "C.jpg"]
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    export_entry = manifest["stages"]["export"]
    assert export_entry["views_used"] == ["A.jpg", "C.jpg"]
    assert export_entry["views_excluded"] == ["B.jpg"]
    # exclusion is a downstream property; index.json itself is not rewritten
    index = json.loads((output / "datasets" / "index.json").read_text(encoding="utf-8"))
    assert all(row["excluded"] is False for row in index["views"])


def test_export_rejects_an_unknown_held_out_view(cube_ply, tmp_path) -> None:
    """A typo must be a config error (exit 2), never a silent un-hold-out."""
    output = tmp_path / "output"
    _write_index(output, {"A.jpg": "missing/A.jpg"})
    views = tmp_path / "heldout.txt"
    views.write_text("TYPO.jpg\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "export",
            "--mesh",
            str(cube_ply),
            "--output",
            str(output),
            "--views-file",
            str(views),
        ],
    )
    assert result.exit_code == 2, result.output
    assert "not in index.json" in result.output


def test_run_stops_honestly_when_inputs_are_missing(tiny_dataset, tmp_path) -> None:
    """`run` must stop with exit 3 when the stage it starts from has no inputs - never fake success."""
    result = runner.invoke(
        app,
        ["run", "--input", str(tiny_dataset), "--output", str(tmp_path / "output"),
         "--from", "isolate", "--to", "export"],
    )
    assert result.exit_code == 3, result.output
    assert "run `obj3d ingest` first" in result.output
