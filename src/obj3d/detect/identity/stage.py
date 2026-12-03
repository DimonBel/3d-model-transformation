"""Stage 3 — identity (pre-SfM pass, ARCHITECTURE.md §2 row 3).

Seed from ``detections/selection.json``; for every candidate compute a DINOv2 appearance
similarity against the seed crop plus crop-level local-feature verification (ORB/SIFT). Accepted
views feed the segment stage; ambiguous views are reported, never guessed.

This is the *appearance* pass. The geometric pass (shared COLMAP tracks) is ``identity_recheck``
after cameras — 1c — and is explicitly absent here (``evidence.tracks: null``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...config import Config
from ...context import RunContext
from ...contracts import StageResult
from ...errors import StageError, UsageError
from ...inference import free_gpu, resolve_device, torch_peak_mb
from ...io.atomic import atomic_write_json, read_json
from ...io.images import load_rgb
from ...io.index import Index
from ...profiling.meter import Meter
from ...profiling.stats import build_stats, write_stats
from ..boxes import box_area, box_iou
from ..selection import load_selection
from .embedding import DinoEmbedder, crop_rgb
from .local_features import match_crops
from .match import ACCEPTED, AMBIGUOUS, REJECTED, decide

STAGE = "identity"


def _read_candidates(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise StageError(f"candidates.json missing at {path}; run `obj3d detect` first")
    return read_json(path)


def _seed_candidate_index(entry: dict[str, Any], seed_box: list[float]) -> int | None:
    best_index, best_iou = None, -1.0
    for candidate in entry.get("candidates", []):
        value = box_iou(candidate["box"], seed_box)
        if value > best_iou:
            best_iou, best_index = value, candidate.get("candidate_index")
    return best_index if best_iou > 0.5 else None


def run(cfg: Config, ctx: RunContext, *, limit: int | None = None) -> StageResult:
    section = dict(ctx.section(STAGE))
    index = ctx.load_index()
    ctx.resolve_exclusions(index)
    candidates = _read_candidates(ctx.out("detections", "candidates.json"))
    selection_path = ctx.out("detections", "selection.json")
    if not selection_path.is_file():
        raise StageError("selection.json missing; run `obj3d detect` first")
    selection = load_selection(selection_path)
    seed = selection.get("seed") or {}
    if not seed.get("image_name"):
        raise UsageError("selection.json has no seed; re-run detect with --prompt/--select")

    seed_name = str(seed["image_name"])
    seed_box = [float(v) for v in seed["box"]]
    seed_view = index.by_name(seed_name)
    if seed_view is None:
        raise StageError(f"seed image {seed_name!r} is not in index.json")

    by_view: dict[str, dict[str, Any]] = {v["image_name"]: v for v in candidates.get("views", [])}
    device, fallback_reason = resolve_device(str(cfg.get("run.device", "auto")))
    if fallback_reason:
        ctx.logger.warning(STAGE, "device_fallback", f"running on CPU: {fallback_reason}")

    models_cfg = dict(section.get("models") or {})
    min_similarity = float(section.get("min_appearance_similarity", 0.55))
    min_inliers = int(section.get("min_local_inliers", 25))
    appearance_weight = float(section.get("appearance_weight", 0.6))
    method = str(section.get("local_feature", "sift"))
    context = float(section.get("crop_context", 0.15))
    ambiguous_margin = float(section.get("ambiguous_margin", 0.08))

    meter = Meter().start()
    embedder = DinoEmbedder(
        model_id=str(models_cfg.get("dinov2", "facebook/dinov2-small")),
        weights_key=str(section.get("weights_key", "dinov2-small")),
        device=device,
    ).load()

    seed_rgb = load_rgb(ctx.image_path(seed_view.image_path))
    seed_crop = crop_rgb(seed_rgb, seed_box, context=context)
    seed_embedding = embedder.embed(seed_crop)
    seed_area = box_area(seed_box)

    names = [v.image_name for v in index.active() if v.image_name not in set(ctx.exclude_views)]
    if limit:
        names = names[: int(limit)]

    rows: list[dict[str, Any]] = []
    accepted = rejected = ambiguous = 0
    try:
        for name in names:
            view = index.by_name(name)
            assert view is not None
            entry = by_view.get(name)
            if entry is None or not entry.get("candidates"):
                rows.append(
                    {
                        "view_id": view.view_id,
                        "image_name": name,
                        "decision": REJECTED,
                        "reason": "no_candidates",
                        "candidate_index": None,
                        "box": None,
                        "score": 0.0,
                        "evidence": {"appearance": None, "local_inliers": 0, "tracks": None},
                    }
                )
                rejected += 1
                continue

            if name == seed_name:
                rows.append(
                    {
                        "view_id": view.view_id,
                        "image_name": name,
                        "decision": ACCEPTED,
                        "reason": "seed",
                        "candidate_index": _seed_candidate_index(entry, seed_box),
                        "box": [round(float(v), 3) for v in seed_box],
                        "score": 1.0,
                        "evidence": {
                            "appearance": 1.0,
                            "local_inliers": None,
                            "tracks": None,
                            "seed": True,
                        },
                    }
                )
                accepted += 1
                continue

            rgb = load_rgb(ctx.image_path(view.image_path))
            best: dict[str, Any] | None = None
            for candidate in entry["candidates"]:
                box = [float(v) for v in candidate["box"]]
                try:
                    crop = crop_rgb(rgb, box, context=context)
                except ValueError:
                    continue
                appearance = float(seed_embedding @ embedder.embed(crop))
                local = match_crops(seed_crop, crop, method=method, min_matches=6)
                decision = decide(
                    appearance=appearance,
                    local_inliers=int(local["inliers"]),
                    min_similarity=min_similarity,
                    min_inliers=min_inliers,
                    appearance_weight=appearance_weight,
                    seed_area=seed_area,
                    candidate_area=box_area(box),
                    local_matches=int(local["matches"]),
                    extra={"local_method": method, "homography_ok": local.get("homography_ok")},
                )
                if best is None or decision.score > best["score"]:
                    best = {
                        "decision": decision.decision,
                        "reason": decision.reason,
                        "score": decision.score,
                        "evidence": decision.evidence,
                        "candidate_index": candidate.get("candidate_index"),
                        "box": box,
                    }
            if best is None:
                rows.append(
                    {
                        "view_id": view.view_id,
                        "image_name": name,
                        "decision": REJECTED,
                        "reason": "no_usable_crop",
                        "candidate_index": None,
                        "box": None,
                        "score": 0.0,
                        "evidence": {"appearance": None, "local_inliers": 0, "tracks": None},
                    }
                )
                rejected += 1
                continue

            rows.append(
                {
                    "view_id": view.view_id,
                    "image_name": name,
                    "decision": best["decision"],
                    "reason": best["reason"],
                    "candidate_index": best["candidate_index"],
                    "box": [round(float(v), 3) for v in best["box"]],
                    "score": best["score"],
                    "evidence": best["evidence"],
                }
            )
            accepted += best["decision"] == ACCEPTED
            rejected += best["decision"] == REJECTED
            ambiguous += best["decision"] == AMBIGUOUS
            ctx.logger.info(
                STAGE,
                "view",
                best["decision"],
                image=name,
                appearance=best["evidence"].get("appearance"),
                inliers=best["evidence"].get("local_inliers"),
                score=best["score"],
            )
    finally:
        embedder.close()
        free_gpu()
        meter.stop()

    torch_peak = torch_peak_mb()
    payload = {
        "schema_version": 1,
        "seed": {
            "image_name": seed_name,
            "box": [round(float(v), 3) for v in seed_box],
            "view_id": seed_view.view_id,
        },
        "embedder": {
            "model": str(models_cfg.get("dinov2", "facebook/dinov2-small")),
            "device": device,
            "fallback_reason": fallback_reason,
            "torch_peak_mb": torch_peak,
        },
        "params": {
            "min_appearance_similarity": min_similarity,
            "min_local_inliers": min_inliers,
            "appearance_weight": appearance_weight,
            "local_feature": method,
            "crop_context": context,
            "ambiguous_margin": ambiguous_margin,
        },
        "counts": {
            "views": len(rows),
            "accepted": accepted,
            "rejected": rejected,
            "ambiguous": ambiguous,
        },
        "views": rows,
    }
    identity_path = atomic_write_json(ctx.out("detections", "identity.json"), payload)

    stats = build_stats(
        stage=STAGE,
        status="ok",
        meter=meter,
        counters={
            "views": len(rows),
            "accepted": accepted,
            "rejected": rejected,
            "ambiguous": ambiguous,
            "device": device,
            "fallback_reason": fallback_reason,
            "torch_peak_mb": torch_peak,
            "model_id": str(models_cfg.get("dinov2", "facebook/dinov2-small")),
        },
        views_used=[r["image_name"] for r in rows if r["decision"] == ACCEPTED],
        views_excluded=sorted(ctx.exclude_views),
        run_id=ctx.run_id,
        config_hash=ctx.config_hash,
    )
    write_stats(ctx.out("detections", "stats_identity.json"), stats)
    ctx.logger.info(STAGE, "done", f"{accepted} accepted, {ambiguous} ambiguous, {rejected} rejected")
    return StageResult(
        stage=STAGE,
        status="ok",
        outputs=[identity_path, ctx.out("detections", "stats_identity.json")],
        stats=stats,
        message=f"{accepted} accepted / {ambiguous} ambiguous / {rejected} rejected",
    )
