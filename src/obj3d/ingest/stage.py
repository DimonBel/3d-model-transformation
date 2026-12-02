"""Stage 1 — ingest (ARCHITECTURE.md §2 row 1).

Real work only: discover, hash, decode, read EXIF, measure blur/exposure, group duplicates,
write ``output/datasets/{manifest,index}.json`` plus ``stats.json`` (with a measured meter).
The input folder is opened read-only and never modified.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ..config import REPO_ROOT, Config
from ..context import RunContext
from ..contracts import StageResult
from ..errors import ConfigError, StageError, UsageError
from ..io.alignment import index_covers
from ..io.atomic import atomic_write_json
from ..io.images import exif_summary, load_gray_small, oriented_size
from ..io.index import Index
from ..profiling.meter import Meter
from ..profiling.stats import build_stats, utc_now, write_stats
from .duplicates import group_duplicates, phash
from .manifest import build_manifest, manifest_summary
from .quality import blur_score, exposure_stats, quality_score

STAGE = "ingest"
PREVIEW_LONG_SIDE = 1024


def discover_images(
    root: Path,
    *,
    formats: list[str],
    recursive: bool,
    limit: int | None = None,
) -> list[Path]:
    """Sorted image candidates under ``root`` (deterministic, case-insensitive suffixes)."""
    if not root.is_dir():
        raise UsageError(f"input directory does not exist: {root}")
    suffixes = {s.lower() for s in formats}
    iterator = root.rglob("*") if recursive else root.glob("*")
    found = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in suffixes and not path.name.startswith(".")
    ]
    found.sort(key=lambda p: p.relative_to(root).as_posix().casefold())
    if limit is not None:
        if limit <= 0:
            raise ConfigError("ingest.limit must be a positive integer")
        found = found[:limit]
    return found


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _measure(path: Path, root: Path, section: dict[str, Any], *, apply_exif: bool) -> dict[str, Any]:
    """One manifest record. Never raises for a bad file: it returns status='rejected'."""
    rel = path.relative_to(root).as_posix()
    record: dict[str, Any] = {
        "image_name": path.name,
        "image_path": rel,
        "status": "ok",
        "reason": None,
    }
    try:
        record["bytes"] = path.stat().st_size
        record["sha256"] = _sha256(path)
        width, height = oriented_size(path)
        record["width"], record["height"] = int(width), int(height)
        record["format"] = path.suffix.lower().lstrip(".")
    except Exception as exc:
        record.update({"status": "rejected", "reason": f"unreadable: {type(exc).__name__}: {exc}"})
        return record

    min_side = int(section.get("min_short_side", 0) or 0)
    if min_side and min(width, height) < min_side:
        record.update({"status": "rejected", "reason": f"too_small<{min_side}px"})

    try:
        exif = exif_summary(path, width=width)
    except Exception as exc:  # pragma: no cover - defensive
        exif = {"orientation": 1, "error": f"{type(exc).__name__}: {exc}"}
    record["exif"] = exif
    record["orientation"] = int(exif.get("orientation", 1) or 1)
    record["focal_prior_px"] = exif.get("focal_prior_px")

    if record["status"] == "ok":
        try:
            gray = load_gray_small(path, PREVIEW_LONG_SIDE, apply_exif=apply_exif)
            blur = blur_score(gray)
            exposure = exposure_stats(gray)
            score, reason = quality_score(
                blur=blur,
                clip_fraction=exposure["clip_fraction"],
                blur_min=float(section.get("blur_laplacian_min", 60.0)),
                clip_max=float(section.get("exposure_clip_fraction_max", 0.10)),
            )
            record["blur"] = {"laplacian_var": round(blur, 3), "preview_long_side": PREVIEW_LONG_SIDE}
            record["exposure"] = {k: round(v, 5) for k, v in exposure.items()}
            record["quality"] = round(score, 4)
            record["quality_reason"] = reason
            record["phash"] = phash(gray)
        except Exception as exc:
            record.update(
                {"status": "rejected", "reason": f"decode_failed: {type(exc).__name__}: {exc}"}
            )
    return record


def resolve_data_dir(config: Config, ctx: RunContext) -> Path:
    """``--input/--data`` wins, then ``run.dataset`` as ``data/<name>``, then ``data/``."""
    if ctx.data_dir is not None:
        return Path(ctx.data_dir)
    dataset = config.get("run.dataset")
    if dataset:
        candidate = Path(dataset)
        if not candidate.is_absolute():
            candidate = REPO_ROOT / "data" / dataset
        return candidate
    return REPO_ROOT / "data"


def _ingest(
    cfg: Config,
    ctx: RunContext,
    section: dict[str, Any],
    data_root: Path,
    limit: int | None,
) -> tuple[Index, dict[str, Any], dict[str, Any]]:
    """Do the work; return ``(index, manifest, summary)``."""
    ctx.logger.info(STAGE, "start", "scanning input folder", input=str(data_root), limit=limit)
    paths = discover_images(
        data_root,
        formats=list(section.get("formats", [".jpg", ".jpeg", ".png"])),
        recursive=bool(section.get("recursive", True)),
        limit=int(limit) if limit else None,
    )
    if not paths:
        raise StageError(f"no images found under {data_root}")

    apply_exif = bool(section.get("apply_exif_orientation", True))
    records: list[dict[str, Any]] = []
    for path in paths:
        record = _measure(path, data_root, section, apply_exif=apply_exif)
        records.append(record)
        ctx.logger.info(
            STAGE,
            "image",
            record.get("reason") or "measured",
            image=record["image_name"],
            status=record["status"],
            width=record.get("width"),
            height=record.get("height"),
        )

    usable = [r for r in records if r["status"] == "ok"]
    if not usable:
        raise StageError(
            "every discovered image was rejected",
            detail="; ".join(f"{r['image_name']}: {r.get('reason')}" for r in records[:5]),
        )

    # duplicates only among usable images, in deterministic order
    hashes = {r["image_name"]: r["phash"] for r in usable if r.get("phash")}
    group_of, duplicate_of = group_duplicates(
        hashes, int(section.get("duplicate_phash_threshold", 6))
    )
    for record in usable:
        name = record["image_name"]
        record["duplicate_group"] = group_of.get(name)
        record["duplicate_of"] = duplicate_of.get(name)

    index = Index.build(
        dataset=cfg.get("run.dataset") or data_root.name,
        entries=[
            (
                r["image_name"],
                r["image_path"],
                r["width"],
                r["height"],
                r["sha256"],
                r.get("focal_prior_px"),
            )
            for r in usable
        ],
    )
    quality_by_name = {r["image_name"]: float(r.get("quality", 1.0)) for r in usable}
    for view in index.views:
        view.quality = quality_by_name.get(view.image_name, 1.0)

    manifest = build_manifest(
        dataset=index.dataset,
        source_root=data_root,
        params=section,
        config_hash=ctx.config_hash,
        records=records,
        created_at=utc_now(),
    )

    datasets_dir = ctx.ensure("datasets")
    atomic_write_json(datasets_dir / "manifest.json", manifest)
    index.save(datasets_dir / "index.json")
    index_covers(ctx.output_root, index)  # manifest <-> index agreement, fails loudly

    return index, manifest, manifest_summary(manifest)


def run(cfg: Config, ctx: RunContext) -> StageResult:
    section = dict(ctx.section(STAGE))
    data_root = resolve_data_dir(cfg, ctx)
    limit = section.get("limit")
    if limit is None:
        limit = cfg.get("ingest.limit")

    with Meter() as meter:
        index, manifest, summary = _ingest(cfg, ctx, section, data_root, limit)

    usable = len(index.views)
    total = int(manifest["counts"]["discovered"])
    ctx.logger.info(
        STAGE,
        "done",
        f"ingested {usable}/{total} images",
        duplicate_groups=summary.get("duplicate_groups"),
        duplicates=summary.get("duplicates"),
        with_focal_prior=summary.get("with_focal_prior"),
    )

    stats = build_stats(
        stage=STAGE,
        status="ok",
        meter=meter,
        counters={
            "discovered": total,
            "used": usable,
            "rejected": total - usable,
            "duplicate_groups": summary.get("duplicate_groups", 0),
            "duplicates": summary.get("duplicates", 0),
            "with_focal_prior": summary.get("with_focal_prior", 0),
            "mean_quality": round(
                sum(float(v.quality) for v in index.views) / max(1, usable), 4
            ),
        },
        views_used=index.names(),
        views_excluded=[],
        run_id=ctx.run_id,
        config_hash=ctx.config_hash,
    )
    datasets_dir = ctx.out("datasets")
    write_stats(datasets_dir / "stats.json", stats)
    ctx.write_run_manifest(
        {"ingest": {"views_used": sorted(index.names()), "views_excluded": []}}, index=index
    )
    return StageResult(
        stage=STAGE,
        status="ok",
        outputs=[
            datasets_dir / "manifest.json",
            datasets_dir / "index.json",
            datasets_dir / "stats.json",
        ],
        stats=stats,
        message=f"{usable} views from {total} files",
    )
