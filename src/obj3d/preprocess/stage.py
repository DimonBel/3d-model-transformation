"""Stage 5 — preprocess (ARCHITECTURE.md §2 row 5; the first F2-honouring stage).

Resolves the held-out list, deactivates unusable views with a reason, measures overlap with a
declared proxy, and writes ``output/datasets/viewset.json`` — the single artefact that tells the
downstream stages (and the benchmark's leak check) which views are usable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import Config
from ..context import RunContext
from ..contracts import StageResult
from ..errors import ConfigError, StageError
from ..io.alignment import check_consistency
from ..io.atomic import atomic_write_json, read_json
from ..io.index import Index
from ..io.images import oriented_size
from ..profiling.meter import Meter
from ..profiling.stats import build_stats, write_stats
from .filter import Drop, apply_drops, decide_drops, reset_preprocess_drops
from .overlap import METHOD as OVERLAP_METHOD
from .overlap import neighbour_counts

STAGE = "preprocess"


def _load(path: Path, what: str) -> dict[str, Any]:
    if not path.is_file():
        raise StageError(f"{what} missing at {path}")
    return read_json(path)


def _mask_index(masks: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["image_name"]: row for row in masks.get("views", [])}


def _assert_mask_alignment(index: Index, masks: dict[str, dict[str, Any]], data_root: Path) -> None:
    """Masks must be exactly the original image size — no silent rotation or resize (F3/§4)."""
    problems: list[str] = []
    for view in index.views:
        row = masks.get(view.image_name)
        if row is None or not row.get("mask_path"):
            continue
        if int(row.get("image_width", -1)) != view.width or int(row.get("image_height", -1)) != view.height:
            problems.append(
                f"{view.image_name}: masks.json says {row.get('image_width')}x{row.get('image_height')}, "
                f"index says {view.width}x{view.height}"
            )
            continue
        try:
            width, height = oriented_size(data_root / view.image_path)
        except OSError as exc:
            problems.append(f"{view.image_name}: unreadable image ({exc})")
            continue
        if (width, height) != (view.width, view.height):
            problems.append(
                f"{view.image_name}: image is {width}x{height} on disk but index says {view.width}x{view.height}"
            )
    if problems:
        raise StageError("mask/image alignment check failed", detail="; ".join(problems[:6]))


def run(cfg: Config, ctx: RunContext) -> StageResult:
    section = dict(ctx.section(STAGE))
    index = ctx.load_index()
    # 1. held-out resolution: unknown names are a config error (exit 2), not a silent no-op (F2)
    excluded = ctx.resolve_exclusions(index)

    data_root = ctx.data_root()
    manifest = _load(ctx.out("datasets", "manifest.json"), "manifest.json")
    masks = _load(ctx.out("masks", "masks.json"), "masks.json")
    manifest_by_name = {row["image_name"]: row for row in manifest.get("images", [])}
    masks_by_name = _mask_index(masks)
    _assert_mask_alignment(index, masks_by_name, data_root)

    stale = check_consistency(ctx.output_root)
    if stale:
        raise StageError("cross-artefact consistency check failed", detail="; ".join(stale[:6]))

    meter = Meter().start()
    restored = reset_preprocess_drops(index)
    if restored:
        ctx.logger.info(STAGE, "reset", f"re-enabled {restored} view(s) from a previous preprocess run")
    ingest_cfg = dict(ctx.config.section("ingest"))
    drops = decide_drops(
        index=index,
        manifest=manifest_by_name,
        masks=masks_by_name,
        ingest_cfg=ingest_cfg,
        pp_cfg=section,
        excluded=set(excluded),
    )
    applied = apply_drops(index, drops)

    # 2. overlap proxy over the surviving views (declared method, declared limits)
    overlap_cfg = dict(section.get("overlap") or {})
    overlap_enabled = bool(overlap_cfg.get("enabled", True))
    similarity_min = float(overlap_cfg.get("similarity_min", 0.75))
    min_neighbours = int(overlap_cfg.get("min_neighbours", 2))
    surviving = [v.image_name for v in index.active() if v.image_name not in set(excluded)]
    hashes = {
        name: (manifest_by_name.get(name, {}).get("phash") or "")
        for name in surviving
    }
    counts, best = ({}, {})
    drop_low_overlap = bool(overlap_cfg.get("drop_low_overlap", False))
    if overlap_enabled and len(surviving) > 1:
        counts, best = neighbour_counts(
            {k: v for k, v in hashes.items() if v}, similarity_min=similarity_min
        )
        low = [
            Drop(name, "low_overlap", f"{counts.get(name, 0)} neighbours < {min_neighbours}")
            for name in surviving
            if counts.get(name, 0) < min_neighbours
        ]
        if drop_low_overlap and low and len(low) < len(surviving) - 1:
            applied.extend(apply_drops(index, low))
        elif low:
            # Advisory only. The pHash proxy cannot tell "unrelated view" from "same scene seen
            # from a different angle", so dropping on it would remove good views (it did on
            # Ignatius: the seed frame scored 0 neighbours). Record the flag; let geometry decide.
            ctx.logger.warning(
                STAGE,
                "overlap_advisory",
                f"{len(low)} view(s) below the neighbour threshold; not dropped "
                "(preprocess.overlap.drop_low_overlap=false)",
            )

    # 3. the resolved downstream view set
    excluded_set = set(excluded)
    rows: list[dict[str, Any]] = []
    for view in index.views:
        is_excluded = view.image_name in excluded_set
        row: dict[str, Any] = {
            "view_id": view.view_id,
            "image_name": view.image_name,
            "image_path": view.image_path,
            "width": view.width,
            "height": view.height,
            "active": bool(view.active),
            "excluded": is_excluded,
            "drop_reason": "held_out" if is_excluded else view.drop_reason,
            "mask_state": (masks_by_name.get(view.image_name) or {}).get("mask_state"),
            "quality": view.quality,
            "neighbours": counts.get(view.image_name),
            "max_similarity": round(best[view.image_name], 4) if view.image_name in best else None,
            "overlap_ok": (
                None
                if not overlap_enabled or view.image_name not in counts
                else counts.get(view.image_name, 0) >= min_neighbours
            ),
        }
        rows.append(row)

    usable = [r["image_name"] for r in rows if r["active"] and not r["excluded"]]
    drop_counts: dict[str, int] = {}
    for row in rows:
        reason = row["drop_reason"]
        if reason:
            drop_counts[reason] = drop_counts.get(reason, 0) + 1

    viewset = {
        "schema_version": 1,
        "run_id": ctx.run_id,
        "config_hash": ctx.config_hash,
        "views_file_sha256": ctx.views_file_sha256,
        "overlap": {
            "method": OVERLAP_METHOD,
            "enabled": overlap_enabled,
            "similarity_min": similarity_min,
            "min_neighbours": min_neighbours,
            "limits": "global pHash similarity: blind to rotation/scale/occlusion; not a coverage metric",
        },
        "counts": {
            "total": len(rows),
            "active": sum(1 for r in rows if r["active"]),
            "excluded": sum(1 for r in rows if r["excluded"]),
            "usable": len(usable),
            "dropped": drop_counts,
        },
        "views": rows,
    }
    viewset_path = atomic_write_json(ctx.out("datasets", "viewset.json"), viewset)
    preprocess_payload = {
        "schema_version": 1,
        "params": section,
        "rules": [
            "unreadable (manifest status)",
            "no_mask (MaskState.ABSENT)",
            "tiny_object / mask_too_large (mask area ratio)",
            "duplicate (duplicate_of; the representative is kept)",
            "blurry (Laplacian variance)",
            "exposure (clipped fraction)",
            "low_overlap (pHash neighbour proxy)",
        ],
        "drops": [{"image_name": d.image_name, "reason": d.reason, "detail": d.detail} for d in applied],
        "counts": viewset["counts"],
    }
    atomic_write_json(ctx.out("datasets", "preprocess.json"), preprocess_payload)

    index.touch(STAGE)
    index_path = index.save(ctx.out("datasets", "index.json"))
    meter.stop()

    stats = build_stats(
        stage=STAGE,
        status="ok",
        meter=meter,
        counters={
            "views": len(rows),
            "usable": len(usable),
            "excluded": len(excluded),
            "dropped": sum(drop_counts.values()),
            **{f"drop_{k}": v for k, v in sorted(drop_counts.items())},
            "overlap_method": OVERLAP_METHOD if overlap_enabled else "disabled",
            "mean_neighbours": _mean(r["neighbours"] for r in rows if r["neighbours"] is not None),
        },
        views_used=usable,
        views_excluded=sorted(excluded),
        run_id=ctx.run_id,
        config_hash=ctx.config_hash,
    )
    write_stats(ctx.out("datasets", "stats_preprocess.json"), stats)
    ctx.write_run_manifest(
        {"preprocess": {"views_used": usable, "views_excluded": sorted(excluded)}}, index=index
    )
    ctx.logger.info(
        STAGE,
        "done",
        f"{len(usable)} usable of {len(rows)}",
        excluded=len(excluded),
        dropped=stats["counters"]["dropped"],
    )
    if len(usable) < int(section.get("min_views", 8)):
        raise StageError(
            f"only {len(usable)} usable views remain (preprocess.min_views={section.get('min_views')}); "
            "the pipeline cannot continue with this set",
            detail="see datasets/viewset.json for the per-view reasons",
        )
    return StageResult(
        stage=STAGE,
        status="ok",
        outputs=[viewset_path, ctx.out("datasets", "preprocess.json"), index_path],
        stats=stats,
        message=f"{len(usable)} usable of {len(rows)} views ({len(excluded)} held out)",
    )


def _mean(values) -> float | None:
    items = [float(v) for v in values if v is not None]
    return round(sum(items) / len(items), 3) if items else None
