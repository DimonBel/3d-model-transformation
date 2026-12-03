"""``obj3d`` command line.

Every stage is a command. Stages that are not implemented in this build exit **3** with an
explicit message — never a fake success (task 1a, ARCHITECTURE.md §6).

    obj3d doctor [--json] [--colmap PATH]
    obj3d ingest --config ... --profile ... --input DIR [--limit N]
    obj3d export --config ... --mesh PATH
    obj3d detect|identity|segment|preprocess|cameras|identity-recheck|reconstruct|isolate|run
"""

from __future__ import annotations

import hashlib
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
from .errors import EXIT_ENV, EXIT_OK, EXIT_STAGE, Obj3dError, UsageError
from .io.atomic import atomic_write_json, ensure_dir

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Object-centric 3D reconstruction pipeline (one isolated, textured object).",
)

# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _parse_sets(values: list[str] | None) -> dict[str, Any]:
    """``--set a.b=12`` -> ``{"a": {"b": 12}}`` with YAML scalar parsing."""
    import yaml

    out: dict[str, Any] = {}
    for item in values or []:
        if "=" not in item:
            raise UsageError(f"--set expects KEY=VALUE, got {item!r}")
        dotted, raw = item.split("=", 1)
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise UsageError(f"--set value is not valid YAML: {raw!r} ({exc})") from exc
        node = out
        parts = dotted.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return out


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
    views_file_sha256 = None
    if views_file is not None:
        names = _read_views_file(views_file)
        excluded += names
        views_file_sha256 = hashlib.sha256(views_file.read_bytes()).hexdigest()
    ctx = RunContext.create(
        cfg,
        output_root=output,
        data_dir=data,
        verbose=verbose,
        run_id=run_id,
        exclude_views=excluded,
        views_file_sha256=views_file_sha256,
    )
    return ctx


def _run_stage(stage: str, cfg: Config, ctx: RunContext, **options: Any) -> int:
    from .contracts import IMPLEMENTED_STAGES

    if stage not in IMPLEMENTED_STAGES:
        typer.secho(unimplemented_message(stage), fg=typer.colors.RED, err=True)
        ctx.logger.error(stage, "not_implemented", "stage not implemented in this build")
        return EXIT_STAGE

    try:
        if stage == "ingest":
            from .ingest.stage import run as ingest_run

            result = ingest_run(cfg, ctx)
        elif stage == "detect":
            from .detect.stage import run as detect_run

            result = detect_run(
                cfg,
                ctx,
                select=options.get("select"),
                assume_yes=bool(options.get("assume_yes")),
                limit=options.get("limit"),
            )
        elif stage == "identity":
            from .detect.identity.stage import run as identity_run

            result = identity_run(cfg, ctx, limit=options.get("limit"))
        elif stage == "segment":
            from .segment.stage import run as segment_run

            result = segment_run(
                cfg,
                ctx,
                limit=options.get("limit"),
                changed_only=bool(options.get("changed_only")),
                force=bool(options.get("force")),
            )
        elif stage == "preprocess":
            from .preprocess.stage import run as preprocess_run

            result = preprocess_run(cfg, ctx)
        elif stage == "cameras":
            from .cameras.stage import run as cameras_run

            result = cameras_run(cfg, ctx, force=bool(options.get("force")))
        elif stage == "identity_recheck":
            from .detect.identity.recheck_stage import run as recheck_run

            result = recheck_run(cfg, ctx, force=bool(options.get("force")))
        elif stage == "reconstruct":
            from .reconstruction.runner import run_backend

            result = run_backend(
                cfg,
                ctx,
                backend_name=str(options.get("backend") or cfg.get("reconstruction.backend", "photogrammetry")),
                force=bool(options.get("force")),
                limit=options.get("limit"),
                extra_config=options.get("extra_config"),
            )
        elif stage == "export":
            from .export.stage import run as export_run

            result = export_run(cfg, ctx)
        elif stage == "isolate":
            from .isolate.stage import run as isolate_run

            result = isolate_run(cfg, ctx, force=bool(options.get("force")))
        else:  # pragma: no cover - IMPLEMENTED_STAGES is the single source of truth
            typer.secho(unimplemented_message(stage), fg=typer.colors.RED, err=True)
            return EXIT_STAGE
    except Obj3dError as exc:
        # A failing stage must exit with its documented code, never with a traceback (or a 0).
        ctx.logger.error(stage, "failed", str(exc))
        typer.secho(f"{stage}: {exc}", fg=typer.colors.RED, err=True)
        return exc.exit_code
    except Exception as exc:  # noqa: BLE001 - last line of defence for the CLI contract
        import traceback

        ctx.logger.log(
            "ERROR",
            stage,
            "exception",
            f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc()[-8000:],
        )
        typer.secho(f"{stage}: unexpected {type(exc).__name__}: {exc}", fg=typer.colors.RED, err=True)
        return EXIT_STAGE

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
    from_reconstruction: bool = typer.Option(
        False, "--from-reconstruction",
        help="resolve reconstructions/<backend>/isolated_mesh.ply, else mesh.ply",
    ),
    backend: str | None = typer.Option(None, "--backend", help="backend whose mesh to export"),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    force: bool = typer.Option(False, "--force"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 7: mesh -> GLB / OBJ+MTL / PLY + metadata.json + evaluation.json (F1 provenance)."""
    overrides: dict[str, Any] = {}
    if mesh is not None:
        overrides.setdefault("export", {})["source_mesh"] = str(mesh)
    if from_reconstruction:
        overrides.setdefault("export", {})["source"] = "reconstruction"
    if backend is not None:
        overrides.setdefault("export", {})["backend"] = backend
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
    prompt: str | None = typer.Option(None, "--prompt", help='open-vocabulary prompt, e.g. "gilded statue"'),
    category: str | None = typer.Option(None, "--category"),
    select: str | None = typer.Option(None, "--select", help="manual seed: image.jpg:x0,y0,x1,y1"),
    limit: int | None = typer.Option(None, "--limit", help="only the first N views (smoke runs)"),
    yes: bool = typer.Option(False, "--yes", help="confirm the top candidate when the seed is ambiguous"),
    input_dir: Path | None = typer.Option(None, "--input", "-i"),
    data: Path | None = typer.Option(None, "--data"),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 2: open-vocabulary boxes in original pixels + a confirmed seed."""
    overrides: dict[str, Any] = {}
    if prompt:
        overrides.setdefault("run", {}).setdefault("target", {})["prompt"] = prompt
    if category:
        overrides.setdefault("run", {}).setdefault("target", {})["category"] = category
    cfg = _build_config(config, profile, overrides or None)
    ctx = _build_ctx(cfg, data=input_dir or data, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage("detect", cfg, ctx, select=select, limit=limit, assume_yes=yes)
    raise typer.Exit(code)


@app.command()
def identity(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    limit: int | None = typer.Option(None, "--limit"),
    input_dir: Path | None = typer.Option(None, "--input", "-i"),
    data: Path | None = typer.Option(None, "--data"),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    confirm: bool = typer.Option(False, "--confirm", help="accepted for compatibility; review is in the JSON"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 3: is this the same physical instance? (appearance + local features; tracks in 1c)."""
    cfg = _build_config(config, profile, None)
    ctx = _build_ctx(cfg, data=input_dir or data, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage("identity", cfg, ctx, limit=limit)
    raise typer.Exit(code)


@app.command()
def segment(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    limit: int | None = typer.Option(None, "--limit"),
    input_dir: Path | None = typer.Option(None, "--input", "-i"),
    data: Path | None = typer.Option(None, "--data"),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    changed_only: bool = typer.Option(
        False, "--changed-only", help="repair wave: re-segment only accepted views without a mask"
    ),
    force: bool = typer.Option(False, "--force", help="with --changed-only: also re-segment masked views"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 4: SAM 2 masks in original pixels + masks.json QA."""
    cfg = _build_config(config, profile, None)
    ctx = _build_ctx(cfg, data=input_dir or data, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage("segment", cfg, ctx, limit=limit, changed_only=changed_only, force=force)
    raise typer.Exit(code)


@app.command()
def preprocess(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    input_dir: Path | None = typer.Option(None, "--input", "-i"),
    data: Path | None = typer.Option(None, "--data"),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    force: bool = typer.Option(
        False, "--force", help="accepted for forward compatibility; stages recompute every run"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 5: resolve held-out views, filter unusable views, write datasets/viewset.json."""
    cfg = _build_config(config, profile, None)
    ctx = _build_ctx(cfg, data=input_dir or data, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage("preprocess", cfg, ctx)
    raise typer.Exit(code)


@app.command()
def cameras(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    colmap: str | None = typer.Option(None, "--colmap", help="explicit path to colmap.exe (informational)"),
    input_dir: Path | None = typer.Option(None, "--input", "-i"),
    data: Path | None = typer.Option(None, "--data"),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    force: bool = typer.Option(
        False, "--force", help="accepted for forward compatibility; SfM recomputes every run"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 6: COLMAP sparse SfM on the original images -> camera_models.json + report.json."""
    overrides: dict[str, Any] = {}
    if colmap:
        overrides.setdefault("cameras", {}).setdefault("binaries", {})["colmap"] = colmap
    cfg = _build_config(config, profile, overrides or None)
    ctx = _build_ctx(cfg, data=input_dir or data, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage("cameras", cfg, ctx, force=force)
    raise typer.Exit(code)


@app.command("identity-recheck")
def identity_recheck(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    input_dir: Path | None = typer.Option(None, "--input", "-i"),
    data: Path | None = typer.Option(None, "--data"),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    force: bool = typer.Option(False, "--force", help="re-run even if a recheck already exists"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 3b: re-decide identity from shared COLMAP tracks (ADR-002); never re-runs SfM."""
    cfg = _build_config(config, profile, None)
    ctx = _build_ctx(cfg, data=input_dir or data, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage("identity_recheck", cfg, ctx, force=force)
    raise typer.Exit(code)


@app.command()
def reconstruct(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    backend: str | None = typer.Option(None, "--backend", help="photogrammetry (default)"),
    limit: int | None = typer.Option(None, "--limit", help="use only the first N selected views"),
    set_: list[str] = typer.Option(
        None, "--set", help="override a reconstruction config key, e.g. dense.max_image_size=1000"
    ),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    force: bool = typer.Option(False, "--force", help="rerun even if run.json says complete"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 8: ReconstructionInput -> backend -> mesh/textures/stats (no isolation yet)."""
    extra = _parse_sets(set_)
    cfg = _build_config(config, profile, None)
    ctx = _build_ctx(cfg, data=None, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage(
        "reconstruct", cfg, ctx, backend=backend, force=force, limit=limit, extra_config=extra
    )
    raise typer.Exit(code)


@app.command()
def isolate(
    config: Path | None = typer.Option(None, "--config"),
    profile: str | None = typer.Option(None, "--profile"),
    backend: str | None = typer.Option(None, "--backend"),
    output: Path | None = typer.Option(None, "--output"),
    views_file: Path | None = typer.Option(None, "--views-file"),
    run_id: str | None = typer.Option(None, "--run-id"),
    force: bool = typer.Option(False, "--force", help="accepted for symmetry; isolate always recomputes"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Stage 9: keep the target object only (mask votes + visibility + plane + components)."""
    overrides: dict[str, Any] = {}
    if backend is not None:
        overrides.setdefault("isolate", {})["backend"] = backend
    cfg = _build_config(config, profile, overrides or None)
    ctx = _build_ctx(cfg, data=None, output=output, views_file=views_file, run_id=run_id, verbose=verbose)
    code = _run_stage("isolate", cfg, ctx, force=force)
    raise typer.Exit(code)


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
    """Run the whole chain (ingest -> detect -> ... -> isolate -> export) in order."""
    overrides: dict[str, Any] = {}
    if prompt:
        overrides.setdefault("run", {}).setdefault("target", {})["prompt"] = prompt
    cfg = _build_config(config, profile, overrides or None)
    ctx = _build_ctx(cfg, data=input_dir or data, output=output, views_file=views_file, run_id=run_id, verbose=verbose)

    stages = list(STAGES)
    if from_stage:
        normalised = from_stage.replace("-", "_")
        if normalised not in stages:
            typer.secho(f"unknown stage '{from_stage}'", fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        stages = stages[stages.index(normalised) :]
    if to_stage:
        normalised = to_stage.replace("-", "_")
        if normalised not in STAGES:
            typer.secho(f"unknown stage '{to_stage}'", fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        stages = stages[: stages.index(normalised) + 1]

    # in a full chain export consumes the isolate stage's artefacts; standalone export keeps
    # requiring an explicit --mesh/--from-reconstruction (review F1: never guess a mesh)
    if "export" in stages and not cfg.get("export.source") and not cfg.get("export.source_mesh"):
        cfg.data.setdefault("export", {})["source"] = "reconstruction"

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
