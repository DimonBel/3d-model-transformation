"""Stage 2 — detection (ARCHITECTURE.md §2 row 2, §2.4).

Runs a real open-vocabulary detector (Grounding DINO tiny) or a manual seed box, keeps **all**
candidates in original pixels, and refuses to guess when two instances are equally plausible.
Exits 5 (needs confirmation) instead of picking one; ``--yes`` or ``--select`` is an explicit
human confirmation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import Config
from ..context import RunContext
from ..contracts import StageResult
from ..errors import NeedsConfirmation, StageError, UsageError
from ..inference import free_gpu, resolve_device, torch_peak_mb
from ..io.atomic import atomic_write_json
from ..io.index import Index
from ..profiling.meter import Meter
from ..profiling.stats import build_stats, write_stats
from .backends import build as build_backend
from .boxes import (
    box_area,
    find_image,
    nms,
    parse_select_image,
    rescale_boxes,
    validate_box,
)
from .selection import Candidate, SeedDecision, choose_seed

STAGE = "detect"


def _target_names(cfg: Config, ctx: RunContext, index: Index) -> list[str]:
    """Active, non-held-out views this stage processes."""
    excluded = set(ctx.exclude_views)
    return [v.image_name for v in index.active() if v.image_name not in excluded]


def _resolve_prompt(cfg: Config) -> tuple[str | None, str | None]:
    target = cfg.get("run.target") or {}
    prompt = (target.get("prompt") or cfg.get("detect.text_prompt") or "").strip() or None
    category = (target.get("category") or "").strip() or None
    if prompt and category:
        raise UsageError("give either --prompt or --category, not both")
    return prompt, category


def _collect(
    *,
    cfg: Config,
    ctx: RunContext,
    index: Index,
    prompt: str | None,
    limit: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the detector over the target views; return per-view candidates + model metadata."""
    section = dict(ctx.section(STAGE))
    backend_name = str(section.get("backend", "grounding_dino"))
    device, fallback_reason = resolve_device(str(cfg.get("run.device", "auto")))
    if fallback_reason:
        ctx.logger.warning(STAGE, "device_fallback", f"running on CPU: {fallback_reason}")

    detector = build_backend(backend_name, section, device=device)
    detector.load()
    model_meta = {
        "name": getattr(detector, "name", backend_name),
        "id": getattr(detector, "model_id", None),
        "weights_key": getattr(detector, "weights_key", None),
        "device": device,
        "fallback_reason": fallback_reason,
        "load_s": getattr(detector, "load_s", None),
        "params_m": getattr(detector, "params_m", None),
    }

    names = _target_names(cfg, ctx, index)
    if limit:
        names = names[: int(limit)]
    max_per_image = int(section.get("max_candidates_per_image", 20))
    nms_iou = float(section.get("nms_iou", 0.6))
    min_area_ratio = float(section.get("min_box_area_ratio", 1e-4))

    views: list[dict[str, Any]] = []
    try:
        for name in names:
            view = index.by_name(name)
            assert view is not None
            raw = detector.detect(ctx.image_path(view.image_path), prompt or "")
            boxes = rescale_boxes(
                [list(map(float, b)) for b in raw["boxes"]],
                tuple(raw["det_size"]),
                tuple(raw["orig_size"]),
            )
            candidates: list[dict[str, Any]] = []
            for box, score, label in zip(boxes, raw["scores"], raw["labels"]):
                try:
                    clipped = validate_box(box, view.width, view.height, clip=True)
                except UsageError:
                    ctx.logger.warning(STAGE, "box_dropped", "box outside image after rescale", image=name)
                    continue
                if box_area(clipped) / max(1.0, view.width * view.height) < min_area_ratio:
                    continue
                candidates.append({"box": clipped, "score": float(score), "label": str(label)})
            candidates = nms(candidates, nms_iou)[:max_per_image]
            for position, candidate in enumerate(candidates):
                candidate["candidate_index"] = position
            views.append(
                {
                    "view_id": view.view_id,
                    "image_name": view.image_name,
                    "image_width": view.width,
                    "image_height": view.height,
                    "det_size": list(raw["det_size"]),
                    "candidates": candidates,
                }
            )
            ctx.logger.info(
                STAGE,
                "view",
                f"{len(candidates)} candidates",
                image=name,
                view_id=view.view_id,
            )
    finally:
        detector.close()
        free_gpu()

    model_meta["torch_peak_mb"] = torch_peak_mb()
    return views, model_meta


def _manual_seed(
    *,
    index: Index,
    select: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], SeedDecision]:
    """``--select image.jpg:x0,y0,x1,y1`` — no detector, no weights, explicit human box."""
    image_ref, box = parse_select_image(select)
    image_name = find_image(index, image_ref)
    view = index.by_name(image_name)
    assert view is not None
    box = validate_box(box, view.width, view.height)
    decision = SeedDecision(
        image_name=image_name,
        box=box,
        score=1.0,
        view_id=view.view_id,
        requires_confirmation=False,
        method="cli_select",
    )
    candidate = Candidate(
        view_id=view.view_id,
        image_name=image_name,
        image_width=view.width,
        image_height=view.height,
        box=box,
        score=1.0,
        label="manual",
        source="manual",
        index=0,
    )
    views = [
        {
            "view_id": view.view_id,
            "image_name": image_name,
            "image_width": view.width,
            "image_height": view.height,
            "det_size": [view.width, view.height],
            "candidates": [candidate.to_dict()],
        }
    ]
    model = {"name": "manual", "id": "manual", "weights_key": None, "device": "cpu"}
    return views, model, decision


def run(
    cfg: Config,
    ctx: RunContext,
    *,
    select: str | None = None,
    assume_yes: bool = False,
    limit: int | None = None,
) -> StageResult:
    section = dict(ctx.section(STAGE))
    prompt, category = _resolve_prompt(cfg)
    if not prompt and not category and not select:
        raise UsageError("detect needs --prompt, --category or --select image.jpg:x0,y0,x1,y1")
    index = ctx.load_index()
    ctx.resolve_exclusions(index)  # validates run.exclude_views against the index

    with Meter() as meter:
        if select:
            views, model_meta, decision = _manual_seed(index=index, select=select)
        else:
            views, model_meta = _collect(
                cfg=cfg, ctx=ctx, index=index, prompt=prompt or category, limit=limit
            )
            decision = choose_seed(views, ambiguous_margin=float(section.get("ambiguous_margin", 0.08)))
            if decision is None:
                raise StageError(
                    "detector found no candidate for the target",
                    detail=f"prompt={prompt or category!r}; try --select image.jpg:x0,y0,x1,y1",
                )

    candidates_path = ctx.ensure("detections") / "candidates.json"
    candidates_payload = {
        "schema_version": 1,
        "prompt": prompt,
        "category": category,
        "model": model_meta,
        "params": {
            "box_threshold": section.get("box_threshold"),
            "text_threshold": section.get("text_threshold"),
            "max_image_size": section.get("max_image_size"),
            "nms_iou": section.get("nms_iou"),
            "max_candidates_per_image": section.get("max_candidates_per_image"),
        },
        "counts": {
            "views": len(views),
            "candidates": sum(len(v["candidates"]) for v in views),
            "views_with_candidates": sum(1 for v in views if v["candidates"]),
        },
        "views": views,
    }
    atomic_write_json(candidates_path, candidates_payload)

    confirmed = bool(select) or bool(assume_yes)
    selection = decision.to_selection(
        prompt=prompt,
        category=category,
        model=model_meta,
        confirmed=confirmed or not decision.requires_confirmation,
    )
    if decision.requires_confirmation and not confirmed:
        selection["requires_confirmation"] = True
        selection["confirmation"] = {"method": decision.method, "by": None, "at": None}
    selection_path = atomic_write_json(ctx.out("detections", "selection.json"), selection)

    counts = candidates_payload["counts"]
    stats = build_stats(
        stage=STAGE,
        status="ok",
        meter=meter,
        counters={
            **counts,
            "mean_score": round(
                sum(c["score"] for v in views for c in v["candidates"]) / max(1, counts["candidates"]), 4
            ),
            "device": model_meta.get("device"),
            "fallback_reason": model_meta.get("fallback_reason"),
            "torch_peak_mb": model_meta.get("torch_peak_mb"),
            "model_id": model_meta.get("id"),
            "load_s": model_meta.get("load_s"),
            "ambiguous": len(decision.ambiguous),
            "requires_confirmation": selection["requires_confirmation"],
        },
        views_used=[v["image_name"] for v in views],
        views_excluded=sorted(ctx.exclude_views),
        run_id=ctx.run_id,
        config_hash=ctx.config_hash,
    )
    write_stats(ctx.out("detections", "stats.json"), stats)
    ctx.write_run_manifest(
        {
            "detect": {
                "views_used": [v["image_name"] for v in views],
                "views_excluded": sorted(ctx.exclude_views),
            }
        },
        index=index,
    )

    if selection["requires_confirmation"]:
        raise NeedsConfirmation(
            f"seed is ambiguous in {decision.image_name}: {len(decision.ambiguous)} competing box(es) "
            "within the margin",
            detail="confirm with --select image.jpg:x0,y0,x1,y1 or --yes to accept the top box",
        )

    return StageResult(
        stage=STAGE,
        status="ok",
        outputs=[candidates_path, selection_path, ctx.out("detections", "stats.json")],
        stats=stats,
        message=(
            f"{counts['candidates']} candidates in {counts['views_with_candidates']}/{counts['views']} views; "
            f"seed {decision.image_name}"
        ),
    )
