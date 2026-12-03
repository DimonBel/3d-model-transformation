"""Stage 4 — segmentation (ARCHITECTURE.md §2 row 4, §2.3).

SAM 2.1 prompted by the accepted boxes, one image at a time. Masks are canonical:
``uint8`` PNG, **255 = object**, original H×W, never resized or overwritten by a consumer.

Two modes:

* full run (default) — segment every accepted view, write ``masks.json`` from scratch;
* ``--changed-only`` — the *repair wave* after ``identity_recheck``: only accepted views that do not
  yet have a usable mask are segmented, every other row is preserved verbatim, and the resulting
  mask set is reconciled into ``viewset.json``/``index.json`` (``preprocess.reconcile``) so the
  runner sees the new views **without re-running SfM or preprocess** (R2).
"""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import Config
from ..context import RunContext
from ..contracts import StageResult
from ..errors import StageError
from ..inference import free_gpu, resolve_device, torch_peak_mb
from ..io.atomic import atomic_write_bytes, atomic_write_json, ensure_dir, read_json
from ..io.images import load_rgb
from ..io.index import Index
from ..preprocess.reconcile import reconcile_viewset
from ..profiling.meter import Meter
from ..profiling.stats import build_stats, write_stats
from .backends import build as build_backend
from .qa import ABSENT, CLEAN, OCCLUDED, PARTIAL, mask_metrics, temporal_iou

STAGE = "segment"
USABLE = {"clean", "partial", "occluded"}


def _load_identity(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise StageError(f"identity.json missing at {path}; run `obj3d identity` first")
    return read_json(path)


def _accepted_boxes(identity: dict[str, Any]) -> dict[str, dict[str, Any]]:
    accepted: dict[str, dict[str, Any]] = {}
    for row in identity.get("views", []):
        if row.get("decision") == "accepted" and row.get("box"):
            accepted[str(row["image_name"])] = row
    return accepted


def _write_mask_png(path: Path, mask: np.ndarray) -> tuple[str, int]:
    stream = BytesIO()
    Image.fromarray(mask, mode="L").save(stream, format="PNG")
    payload = stream.getvalue()
    atomic_write_bytes(path, payload)
    return hashlib.sha256(payload).hexdigest(), len(payload)


def _write_preview(path: Path, rgb: np.ndarray, mask: np.ndarray) -> None:
    """Object on white — a human QA artefact, not an input to anything."""
    alpha = (mask > 0)[..., None]
    preview = np.where(alpha, rgb, 255).astype(np.uint8)
    stream = BytesIO()
    Image.fromarray(preview, mode="RGB").save(stream, format="JPEG", quality=85)
    atomic_write_bytes(path, stream.getvalue())


def _load_mask(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("L"), dtype=np.uint8)
    except OSError:  # pragma: no cover - corrupt mask
        return None


def run(
    cfg: Config,
    ctx: RunContext,
    *,
    limit: int | None = None,
    changed_only: bool = False,
    force: bool = False,
) -> StageResult:
    section = dict(ctx.section(STAGE))
    index = ctx.load_index()
    ctx.resolve_exclusions(index)
    identity = _load_identity(ctx.out("detections", "identity.json"))
    accepted = _accepted_boxes(identity)
    excluded = set(ctx.exclude_views)

    masks_path = ctx.out("masks", "masks.json")
    existing: dict[str, dict[str, Any]] = {}
    if masks_path.is_file():
        existing = {row["image_name"]: row for row in read_json(masks_path).get("views", [])}

    # A view can lose identity at the post-SfM recheck. Its old mask is now evidence for a
    # different object and must not survive the repair wave (review F2).
    revoked = sorted(
        name
        for name, row in existing.items()
        if name not in accepted
        and name not in excluded
        and row.get("mask_path")
        and row.get("mask_state") in USABLE
    )

    names_all = [v.image_name for v in index.views if v.image_name not in excluded]
    if changed_only:
        # the whole point of the wave is to give masks to views that are inactive *because* they
        # had none, so it must look at every non-excluded view, not only the currently active ones
        names = names_all
        with_mask = {
            name for name, row in existing.items()
            if row.get("mask_path") and row.get("mask_state") in USABLE
        }
        targets = [name for name in names if name in accepted and name not in with_mask]
    else:
        names = [v.image_name for v in index.active() if v.image_name not in excluded]
        targets = [name for name in names if name in accepted]
    if limit:
        targets = targets[: int(limit)]

    if changed_only and not targets and not revoked:
        ctx.logger.info(STAGE, "noop", "changed-only: every accepted view already has a mask")
        return StageResult(
            stage=STAGE,
            status="skipped",
            outputs=[masks_path] if masks_path.is_file() else [],
            message="changed-only: nothing to re-segment",
        )

    device, fallback_reason = resolve_device(str(cfg.get("run.device", "auto")))
    if fallback_reason:
        ctx.logger.warning(STAGE, "device_fallback", f"running on CPU: {fallback_reason}")

    meter = Meter().start()
    backend_name = str(section.get("backend", "sam2"))
    # A revocation-only wave has nothing to segment; do not require the model to clear stale masks.
    segmenter = build_backend(backend_name, section, device=device) if targets else None
    if segmenter is not None:
        segmenter.load()
    model_meta = {
        "name": backend_name,
        "id": getattr(segmenter, "model_id", None),
        "weights_key": getattr(segmenter, "weights_key", None),
        "device": device,
        "fallback_reason": fallback_reason,
        "load_s": getattr(segmenter, "load_s", None),
        "params_m": getattr(segmenter, "params_m", None),
    }

    masks_dir = ctx.ensure("masks")
    previews = bool(section.get("previews", True))
    if previews:
        ensure_dir(masks_dir / "segmented")

    min_mask_pixels = int(section.get("min_mask_pixels", 2000))
    area_range = section.get("area_vs_box") or [0.35, 1.15]
    occluded_hole_ratio = float(section.get("occluded_hole_ratio", 0.15))

    rows: dict[str, dict[str, Any]] = dict(existing)
    for name in revoked:
        view = index.by_name(name)
        if view is None:  # pragma: no cover - revocation names come from the index
            continue
        mask_path = existing[name].get("mask_path")
        if mask_path:
            try:
                (ctx.output_root / mask_path).unlink(missing_ok=True)
            except OSError:  # pragma: no cover - best effort cleanup; the row is authoritative
                pass
            preview = ctx.output_root / "masks" / "segmented" / f"{Path(name).stem}.jpg"
            try:
                preview.unlink(missing_ok=True)
            except OSError:  # pragma: no cover
                pass
        rows[name] = _absent_row(
            view, reason="identity was revoked by the post-SfM recheck",
            drop_reason="identity_revoked",
        )
        ctx.logger.info(STAGE, "revoked", "cleared stale mask", image=name)
    processed: list[str] = []
    newly_usable: list[str] = []
    try:
        for name in targets:
            view = index.by_name(name)
            assert view is not None
            entry = accepted[name]
            box = [float(v) for v in entry["box"]]
            image_path = ctx.image_path(view.image_path)
            result = segmenter.segment(image_path, [box])[0]
            mask = np.asarray(result["mask"], dtype=np.uint8)
            metrics = mask_metrics(
                mask,
                box=box,
                image_width=view.width,
                image_height=view.height,
                min_mask_pixels=min_mask_pixels,
                box_area_range=(float(area_range[0]), float(area_range[1])),
                occluded_hole_ratio=occluded_hole_ratio,
            )
            processed.append(name)
            if metrics["state"] == ABSENT:
                rows[name] = _absent_row(view, reason=metrics["reason"] or "empty_mask")
                continue

            mask_path = masks_dir / f"{Path(name).stem}.png"
            sha, size = _write_mask_png(mask_path, mask)
            if previews:
                rgb = load_rgb(image_path)
                _write_preview(masks_dir / "segmented" / f"{Path(name).stem}.jpg", rgb, mask)
            rows[name] = {
                "view_id": view.view_id,
                "image_name": name,
                "image_width": view.width,
                "image_height": view.height,
                "mask_path": mask_path.relative_to(ctx.output_root).as_posix(),
                "mask_sha256": sha,
                "mask_bytes": size,
                "mask_state": metrics["state"],
                "drop_reason": None,
                "stability_score": float(result.get("score") or 0.0),
                "area_ratio": metrics["area_ratio"],
                "area_px": metrics["area_px"],
                "box_ioa": metrics["box_ioa"],
                "mask_box_iou": metrics["mask_box_iou"],
                "holes_ratio": metrics["holes_ratio"],
                "border_px": metrics["border_px"],
                "temporal_iou": None,
                "source": backend_name,
                "reason": metrics["reason"],
                "box": [round(float(v), 3) for v in box],
            }
            if existing.get(name, {}).get("mask_path") is None:
                newly_usable.append(name)
            ctx.logger.info(
                STAGE,
                "view",
                metrics["state"],
                image=name,
                area_ratio=metrics["area_ratio"],
                varying=changed_only,
            )
    finally:
        if segmenter is not None:
            segmenter.close()
        free_gpu()
        meter.stop()

    # every index view needs a row (masks.json is a complete join table, §2.3)
    for view in index.views:
        if view.image_name in rows:
            continue
        rows[view.image_name] = (
            _held_out_row(view) if view.image_name in excluded else _absent_row(view, reason="not_processed")
        )

    # temporal IoU over the final set, from the PNGs on disk (works for preserved rows too)
    previous_mask: np.ndarray | None = None
    for view in index.views:
        row = rows[view.image_name]
        if not row.get("mask_path"):
            previous_mask = None
            continue
        mask = _load_mask(ctx.output_root / row["mask_path"])
        row["temporal_iou"] = temporal_iou(previous_mask, mask) if previous_mask is not None else None
        previous_mask = mask

    ordered = [rows[v.image_name] for v in index.views]
    counts = {
        "clean": sum(1 for r in ordered if r["mask_state"] == CLEAN),
        "partial": sum(1 for r in ordered if r["mask_state"] == PARTIAL),
        "occluded": sum(1 for r in ordered if r["mask_state"] == OCCLUDED),
        "absent": sum(1 for r in ordered if r["mask_state"] == ABSENT),
        "held_out": sum(1 for r in ordered if r.get("drop_reason") == "held_out"),
    }
    payload = {
        "schema_version": 1,
        "mask_space": "original_pixels",
        "dtype": "uint8",
        "foreground_value": 255,
        "model": model_meta,
        "params": {
            "backend": backend_name,
            "model": model_meta.get("id"),
            "min_mask_pixels": min_mask_pixels,
            "area_vs_box": list(area_range),
            "occluded_hole_ratio": occluded_hole_ratio,
            "dilate_for_sfm_px": section.get("dilate_for_sfm_px"),
            "changed_only": bool(changed_only),
            "forced": bool(force),
        },
        "counts": counts,
        "views": ordered,
    }
    masks_json = atomic_write_json(masks_path, payload)

    for row in ordered:
        view = index.by_name(row["image_name"])
        if view is None:
            continue
        if row.get("mask_path"):
            view.mask = row["mask_path"]
            view.mask_state = row["mask_state"]
        elif row["mask_state"] == ABSENT:
            view.mask_state = ABSENT
    index.touch(STAGE)
    index.save(ctx.out("datasets", "index.json"))

    # R2: the repair wave updates the view set instead of re-running preprocess/SfM
    reconcile = reconcile_viewset(ctx.output_root, index)
    usable = [r["image_name"] for r in ordered if r.get("mask_path")]
    mean_area = _mean(r["area_ratio"] for r in ordered if r.get("mask_path"))
    mean_stability = _mean(r["stability_score"] for r in ordered if r.get("mask_path"))
    mean_ioa = _mean(r["box_ioa"] for r in ordered if r.get("box_ioa") is not None)

    stats = build_stats(
        stage=STAGE,
        status="ok",
        meter=meter,
        counters={
            "views": len(ordered),
            "processed": len(processed),
            "changed_only": bool(changed_only),
            "newly_usable": len(newly_usable),
            "revoked": len(revoked),
            **counts,
            "mean_area_ratio": mean_area,
            "mean_stability": mean_stability,
            "mean_box_ioa": mean_ioa,
            "device": device,
            "fallback_reason": fallback_reason,
            "torch_peak_mb": torch_peak_mb(),
            "model_id": model_meta.get("id"),
            "load_s": model_meta.get("load_s"),
            "reconciled_views": len(reconcile.get("changed", [])),
        },
        views_used=usable,
        views_excluded=sorted(excluded),
        run_id=ctx.run_id,
        config_hash=ctx.config_hash,
    )
    write_stats(masks_dir / "stats.json", stats)
    ctx.write_run_manifest(
        {"segment": {"views_used": usable, "views_excluded": sorted(excluded)}}, index=index
    )

    return StageResult(
        stage=STAGE,
        status="ok",
        outputs=[masks_json, masks_dir / "stats.json", ctx.out("datasets", "index.json"),
                 ctx.out("datasets", "viewset.json")],
        stats=stats,
        message=(
            f"{len(processed)} segmented"
            + (" (changed-only)" if changed_only else "")
            + (f", {len(revoked)} revoked mask(s) cleared" if revoked else "")
            + f"; masks: {counts['clean']} clean / {counts['partial']} partial / "
            f"{counts['occluded']} occluded / {counts['absent']} absent"
        ),
    )


def _absent_row(view, *, reason: str, drop_reason: str = "no_mask") -> dict[str, Any]:
    return {
        "view_id": view.view_id,
        "image_name": view.image_name,
        "image_width": view.width,
        "image_height": view.height,
        "mask_path": None,
        "mask_sha256": None,
        "mask_state": ABSENT,
        "drop_reason": drop_reason,
        "stability_score": 0.0,
        "area_ratio": 0.0,
        "box_ioa": None,
        "temporal_iou": None,
        "source": None,
        "reason": reason,
    }


def _held_out_row(view) -> dict[str, Any]:
    return {
        "view_id": view.view_id,
        "image_name": view.image_name,
        "image_width": view.width,
        "image_height": view.height,
        "mask_path": None,
        "mask_sha256": None,
        "mask_state": None,
        "drop_reason": "held_out",
        "reason": "benchmark exclusion (F2)",
    }


def _mean(values) -> float | None:
    items = [float(v) for v in values]
    return round(sum(items) / len(items), 4) if items else None
