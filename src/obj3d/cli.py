"""``obj3d`` command line.

Every stage is a command. Stages that are not implemented in this build exit **3** with an
explicit message — never a fake success (task 1a, ARCHITECTURE.md §6).

    obj3d doctor [--json] [--colmap PATH]
    obj3d ingest --config ... --profile ... --input DIR [--limit N]
    obj3d export --config ... --mesh PATH
    obj3d detect|identity|segment|preprocess|cameras|identity-recheck|reconstruct|isolate|run
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil
import typer

from .config import REPO_ROOT, Config, ConfigError, load_config
from .context import RunContext
from .contracts import STAGES, unimplemented_message
from .errors import EXIT_ENV, EXIT_OK, EXIT_STAGE, Obj3dError
from .io.atomic import atomic_write_json, ensure_dir

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Object-centric 3D reconstruction pipeline (one isolated, textured object).",
)

# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _read_views_file(path: Path) -> list[str]:
    if not path.is_file():
        raise ConfigError(f"--views-file not found: {path}")
    names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        names.append(text)
    return names


def _build_config(
    config: Path | None,
    profile: str | None,
    overrides: dict[str, Any] | None = None,
) -> Config:
    return load_config(config_path=config, profile=profile, overrides=overrides)


def _build_ctx(
    cfg: Config,
    *,
    data: Path | None,
    output: Path | None,
    views_file: Path | None,
    run_id: str | None,
    verbose: bool,
) -> RunContext:
    excluded = list(cfg.get("run.exclude_views") or [])
    if views_file is not None:
        excluded += _read_views_file(views_file)
    ctx = RunContext.create(
        cfg,
        output_root=output,
        data_dir=data,
        verbose=verbose,
        run_id=run_id,
        exclude_views=excluded,
    )
    return ctx


def _run_stage(stage: str, cfg: Config, ctx: RunContext) -> int:
    from .contracts import IMPLEMENTED_STAGES

    if stage not in IMPLEMENTED_STAGES:
        typer.secho(unimplemented_message(stage), fg=typer.colors.RED, err=True)
        ctx.logger.error(stage, "not_implemented", "stage not implemented in this build")
        return EXIT_STAGE

    try:
        if stage == "ingest":
            from .ingest.stage import run as ingest_run

            result = ingest_run(cfg, ctx)
        elif stage == "export":
            from .export.stage import run as export_run

            result = export_run(cfg, ctx)
        else:  # pragma: no cover - IMPLEMENTED_STAGES is the single source of truth
            typer.secho(unimplemented_message(stage), fg=typer.colors.RED, err=True)
            return EXIT_STAGE
    except Obj3dError as exc:
        # A failing stage must exit with its documented code, never with a traceback (or a 0).
        ctx.logger.error(stage, "failed", str(exc))
        typer.secho(f"{stage}: {exc}", fg=typer.colors.RED, err=True)
        return exc.exit_code

    for path in result.outputs:
        typer.echo(f"  wrote {path.relative_to(ctx.output_root) if path.is_relative_to(ctx.output_root) else path}")
    typer.secho(f"{stage}: {result.status} — {result.message}", fg=typer.colors.GREEN)
    for warning in result.warnings:
        typer.secho(f"  warning: {warning}", fg=typer.colors.YELLOW)
    return EXIT_OK


def _common_options(fn):  # type: ignore[no-untyped-def]
    """Attach the global options to a command in one place (kept explicit for --help clarity)."""
    return fn


# --------------------------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------------------------


def _check_module(name: str, label: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": label or name, "status": "ok", "blocking": True}
    try:
        module = __import__(name)
        entry["version"] = str(getattr(module, "__version__", "unknown"))
    except Exception as exc:
        entry.update({"status": "fail", "error": f"{type(exc).__name__}: {exc}"})
    return entry


def _find_colmap(configured: str | None) -> Path | None:
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    tools = REPO_ROOT / "tools" / "colmap"
    if tools.is_dir():
        candidates.extend(sorted(tools.rglob("colmap.exe")))
    on_path = shutil.which("colmap")
    if on_path:
        candidates.append(Path(on_path))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _run_help(exe: Path, *args: str) -> str:
    try:
        out = subprocess.run(
            [str(exe), *args, "-h"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return out.stdout + out.stderr
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - env dependent
        return f"<<failed to run: {exc}>>"


def _parse_flags(text: str, needles: tuple[str, ...]) -> dict[str, str | bool | None]:
    """Find option names/values in a COLMAP help dump."""
    found: dict[str, str | bool | None] = {}
    for needle in needles:
        index = text.find(needle)
        found[needle] = True if index >= 0 else False
    return found


def _doctor_colmap(configured: str | None) -> dict[str, Any]:
    exe = _find_colmap(configured)
    entry: dict[str, Any] = {
        "name": "colmap",
        "status": "warn",
        "blocking": False,
        "blocking_for": ["cameras", "reconstruct", "isolate"],
        "path": str(exe) if exe else None,
        "note": "missing COLMAP blocks SfM/dense stages, not ingest/export",
    }
    if exe is None:
        entry["error"] = "colmap.exe not found in config, tools/colmap/, or PATH"
        entry["mask_flags"] = {}
        return entry

    help_text = _run_help(exe)
    version = None
    for line in help_text.splitlines():
        lowered = line.lower()
        if "colmap" in lowered and any(ch.isdigit() for ch in line):
            version = line.strip()
            break
    entry.update({"status": "ok", "version_line": version})

    feature_help = _run_help(exe, "feature_extractor")
    fusion_help = _run_help(exe, "stereo_fusion")
    mesher_help = _run_help(exe, "mesh_texturer")
    patch_help = _run_help(exe, "patch_match_stereo")

    entry["mask_flags"] = {
        "feature_extractor.ImageReader.mask_path": "--ImageReader.mask_path" in feature_help,
        "feature_extractor.ImageReader.camera_mask_path": "--ImageReader.camera_mask_path" in feature_help,
        "stereo_fusion.mask_path": "StereoFusion.mask_path" in fusion_help or "--mask_path" in fusion_help,
        "mesh_texturer.present": "mesh_texturer" in help_text or bool(mesher_help.strip()),
        "patch_match_stereo.present": "patch_match_stereo" in help_text or bool(patch_help.strip()),
    }
    # Record the exact flag spellings we saw, for the backend to consume (review F3).
    entry["mask_flag_lines"] = [
        line.strip()
        for text in (feature_help, fusion_help)
        for line in text.splitlines()
        if "mask_path" in line
    ][:12]
    return entry


def _doctor(configured_colmap: str | None, output_root: Path | None = None) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    python_entry = {
        "name": "python",
        "status": "ok" if sys.version_info[:2] >= (3, 12) else "fail",
        "version": platform.python_version(),
        "executable": sys.executable,
        "in_venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
        "blocking": True,
    }
    checks.append(python_entry)

    for module in ("numpy", "scipy", "cv2", "PIL", "trimesh", "pygltflib", "psutil", "yaml"):
        checks.append(_check_module(module))

    torch_entry: dict[str, Any] = {
        "name": "torch",
        "status": "warn",
        "blocking": False,
        "blocking_for": ["detect", "segment", "reconstruct(gaussian)"],
    }
    try:
        import torch  # type: ignore[import-not-found]

        torch_entry["version"] = torch.__version__
        cuda = bool(torch.cuda.is_available())
        torch_entry["cuda_available"] = cuda
        torch_entry["status"] = "ok" if cuda else "warn"
        if cuda:
            props = torch.cuda.get_device_properties(0)
            torch_entry.update(
                {
                    "device": props.name,
                    "vram_mb": round(props.total_memory / (1024 * 1024), 1),
                    "capability": f"{props.major}.{props.minor}",
                }
            )
    except Exception as exc:
        torch_entry["error"] = f"{type(exc).__name__}: {exc}"
    checks.append(torch_entry)

    checks.append(_doctor_colmap(configured_colmap))

    output_root = Path(output_root) if output_root else (REPO_ROOT / "output")
    disk_entry: dict[str, Any] = {"name": "disk", "status": "ok", "blocking": True}
    try:
        usage = shutil.disk_usage(output_root if output_root.exists() else REPO_ROOT)
        free_gb = round(usage.free / (1024**3), 1)
        disk_entry.update({"path": str(output_root), "free_gb": free_gb})
        if free_gb < 20:
            disk_entry.update({"status": "warn", "blocking": False})
    except OSError as exc:  # pragma: no cover
        disk_entry.update({"status": "fail", "error": str(exc)})
    checks.append(disk_entry)

    ram = psutil.virtual_memory()
    checks.append(
        {
            "name": "memory",
            "status": "ok",
            "blocking": False,
            "total_gb": round(ram.total / (1024**3), 2),
            "available_gb": round(ram.available / (1024**3), 2),
            "cpu_count": psutil.cpu_count(logical=True),
        }
    )

    blocking_failures = [c["name"] for c in checks if c.get("blocking") and c.get("status") == "fail"]
    return {
        "schema_version": 1,
        "platform": platform.platform(),
        "repo_root": str(REPO_ROOT),
        "output_root": str(output_root),
        "checks": checks,
        "blocking_failures": blocking_failures,
        "ok": not blocking_failures,
    }


@app.command()
def doctor(
    json_out: bool = typer.Option(False, "--json", help="print the full report as JSON"),
    colmap: str | None = typer.Option(None, "--colmap", help="explicit path to colmap.exe"),
    output: Path | None = typer.Option(None, "--output", help="where to write doctor.json"),
) -> None:
    """Report the environment: python, packages, torch/CUDA, COLMAP + mask flags, disk, RAM."""
    output_root = Path(output) if output else (REPO_ROOT / "output")
    report = _doctor(colmap, output_root=output_root)
    out_path = ensure_dir(output_root) / "doctor.json"
    atomic_write_json(out_path, report)
    if json_out:
        typer.echo(json.dumps(report, indent=2))
    else:
        typer.echo(f"python      {report['checks'][0].get('version')} ({'venv' if report['checks'][0].get('in_venv') else 'system'})")
        for check in report["checks"]:
            status = check.get("status")
            detail = check.get("version") or check.get("path") or check.get("free_gb") or ""
            typer.echo(f"{check['name']:<12}{status:<6}{detail}")
        typer.echo(f"report      {out_path}")
    if not report["ok"]:
        typer.secho(f"blocking failures: {', '.join(report['blocking_failures'])}", fg=typer.colors.RED, err=True)
        raise typer.Exit(EXIT_ENV)


# --------------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------------


def _stage_options() -> dict[str, Any]:
    return {}


@app.command()
def ingest(
    config: Path | None = typer.Option(None, "--config", exists=False),
    profile: str | None = typer.Option(None, "--profile"),
    input_dir: Path | None = typer.Option(None, "--input", "-i", help="folder of photos (read-only)"),
    data: Path | None = typer.Option(None, "--data", help="alias of --input"),
    output: Path | None = typer.Option(None, "--output"),
    limit: int | None = typer.Option(None, "--limit", help="only the first N sorted images"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    force: bool = typer.Option(False, "--force", help="rerun even if the cache says otherwise"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 1: validate photos, read EXIF, group duplicates, write manifest + index."""
    source = input_dir or data
    overrides: dict[str, Any] = {}
    if limit is not None:
        overrides.setdefault("ingest", {})["limit"] = int(limit)
    cfg = _build_config(config, profile, overrides or None)
    ctx = _build_ctx(cfg, data=source, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage("ingest", cfg, ctx)
    raise typer.Exit(code)


@app.command()
def export(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    mesh: Path | None = typer.Option(None, "--mesh", help="mesh to export (PLY/OBJ/GLB)"),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    force: bool = typer.Option(False, "--force"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 7: mesh -> GLB / OBJ+MTL / PLY + metadata.json + evaluation.json."""
    overrides: dict[str, Any] = {}
    if mesh is not None:
        overrides.setdefault("export", {})["source_mesh"] = str(mesh)
    cfg = _build_config(config, profile, overrides or None)
    ctx = _build_ctx(cfg, data=None, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage("export", cfg, ctx)
    raise typer.Exit(code)


def _not_implemented(stage: str) -> None:
    typer.secho(unimplemented_message(stage), fg=typer.colors.RED, err=True)
    raise typer.Exit(EXIT_STAGE)


@app.command()
def detect(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    prompt: str | None = typer.Option(None, "--prompt"),
    category: str | None = typer.Option(None, "--category"),
    selection: Path | None = typer.Option(None, "--selection"),
) -> None:
    """Stage 2 (not implemented in this build)."""
    _not_implemented("detect")


@app.command()
def identity(
    config: Path | None = typer.Option(None, "--config"),
    confirm: bool = typer.Option(False, "--confirm"),
) -> None:
    """Stage 3 (not implemented in this build)."""
    _not_implemented("identity")


@app.command()
def segment(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    changed_only: bool = typer.Option(False, "--changed-only"),
) -> None:
    """Stage 4 (not implemented in this build)."""
    _not_implemented("segment")


@app.command()
def preprocess(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
) -> None:
    """Stage 5 (not implemented in this build)."""
    _not_implemented("preprocess")


@app.command()
def cameras(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    colmap: str | None = typer.Option(None, "--colmap"),
) -> None:
    """Stage 6 (not implemented in this build)."""
    _not_implemented("cameras")


@app.command("identity-recheck")
def identity_recheck(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
) -> None:
    """Stage 7 of the contract (not implemented in this build)."""
    _not_implemented("identity_recheck")


@app.command()
def reconstruct(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    backend: str | None = typer.Option(None, "--backend"),
) -> None:
    """Stage 8 (not implemented in this build)."""
    _not_implemented("reconstruct")


@app.command()
def isolate(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
) -> None:
    """Stage 9 (not implemented in this build)."""
    _not_implemented("isolate")


@app.command()
def run(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    input_dir: Path | None = typer.Option(None, "--input", "-i"),
    data: Path | None = typer.Option(None, "--data"),
    output: Path | None = typer.Option(None, "--output"),
    prompt: str | None = typer.Option(None, "--prompt"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    from_stage: str | None = typer.Option(None, "--from"),
    to_stage: str | None = typer.Option(None, "--to"),
    force: list[str] = typer.Option(None, "--force"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the chain, stopping honestly at the first stage this build does not implement."""
    overrides: dict[str, Any] = {}
    if prompt:
        overrides.setdefault("run", {}).setdefault("target", {})["prompt"] = prompt
    cfg = _build_config(config, profile, overrides or None)
    ctx = _build_ctx(cfg, data=input_dir or data, output=output, views_file=views_file, run_id=run_id, verbose=verbose)

    stages = list(STAGES)
    if from_stage:
        if from_stage not in stages:
            typer.secho(f"unknown stage '{from_stage}'", fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        stages = stages[stages.index(from_stage) :]
    if to_stage:
        if to_stage not in STAGES:
            typer.secho(f"unknown stage '{to_stage}'", fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        stages = stages[: stages.index(to_stage) + 1]

    for stage in stages:
        typer.secho(f"== {stage}", fg=typer.colors.CYAN)
        code = _run_stage(stage, cfg, ctx)
        if code != EXIT_OK:
            raise typer.Exit(code)
    raise typer.Exit(EXIT_OK)


def main() -> None:
    """Console-script entry point: convert Obj3dError into the documented exit codes."""
    try:
        app()
    except Obj3dError as exc:  # pragma: no cover - typer usually exits first
        typer.secho(f"{exc}", fg=typer.colors.RED, err=True)
        raise SystemExit(exc.exit_code) from exc


if __name__ == "__main__":  # pragma: no cover
    main()
