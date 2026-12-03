"""CLI behaviour: honest exit codes, doctor report, no fake successes."""

from __future__ import annotations

import json
import platform
import sys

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


@pytest.mark.parametrize(
    "command",
    [
        ["detect", "--prompt", "car"],
        ["identity"],
        ["segment"],
        ["preprocess"],
        ["cameras"],
        ["identity-recheck"],
        ["reconstruct"],
        ["isolate"],
    ],
)
def test_unimplemented_stages_exit_three(command: list[str]) -> None:
    result = runner.invoke(app, command)
    assert result.exit_code == 3, result.output
    assert "not implemented in this build" in result.output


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


def test_run_stops_honestly_at_the_first_missing_stage(tiny_dataset, tmp_path) -> None:
    result = runner.invoke(
        app,
        ["run", "--input", str(tiny_dataset), "--output", str(tmp_path / "output")],
    )
    assert result.exit_code == 3, result.output
    assert "not implemented in this build" in result.output
    # ingest really ran before the stop
    assert (tmp_path / "output" / "datasets" / "index.json").is_file()
