"""View filtering rules (ARCHITECTURE.md §2 row 5).

Each rule is a *reason* from the closed set in ``obj3d.io.index.DROP_REASONS``; nothing is dropped
without one, and the evidence that triggered it is kept in ``preprocess.json`` so a human can audit
the decision. Rules run in a fixed order — the first match wins — so results are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..io.index import Index


@dataclass(slots=True)
class Drop:
    image_name: str
    reason: str
    detail: str | None = None


def decide_drops(
    *,
    index: Index,
    manifest: Mapping[str, Mapping[str, Any]],
    masks: Mapping[str, Mapping[str, Any]],
    ingest_cfg: Mapping[str, Any],
    pp_cfg: Mapping[str, Any],
    excluded: set[str] | None = None,
) -> list[Drop]:
    """Apply the per-view rules that do **not** need geometry.

    Order: unreadable -> absent mask -> mask too small/large -> duplicate -> blurry -> exposure.
    Overlap is separate (it needs the surviving set).

    Held-out views are never dropped here: their state is governed by ``run.exclude_views``
    (``excluded: true`` downstream) and they must stay ``active`` so the cameras stage still
    registers them (F2, §5.2 item 2).
    """
    excluded = set(excluded or ())
    blur_min = float(ingest_cfg.get("blur_laplacian_min", 60.0))
    clip_max = float(ingest_cfg.get("exposure_clip_fraction_max", 0.10))
    area_range = pp_cfg.get("mask_area_ratio") or [0.005, 0.85]
    area_min, area_max = float(area_range[0]), float(area_range[1])
    drops: list[Drop] = []

    for view in index.views:
        name = view.image_name
        if name in excluded:
            continue
        row = manifest.get(name) or {}
        mask = masks.get(name) or {}

        if row.get("status") not in (None, "ok"):
            drops.append(Drop(name, "unreadable", str(row.get("reason"))))
            continue

        state = mask.get("mask_state")
        if state == "absent":
            drops.append(Drop(name, "no_mask", str(mask.get("reason") or "absent")))
            continue
        if mask.get("mask_path"):
            ratio = float(mask.get("area_ratio") or 0.0)
            if ratio < area_min:
                drops.append(Drop(name, "tiny_object", f"mask area ratio {ratio:.4f} < {area_min}"))
                continue
            if ratio > area_max:
                drops.append(Drop(name, "mask_too_large", f"mask area ratio {ratio:.4f} > {area_max}"))
                continue

        duplicate_of = row.get("duplicate_of")
        if duplicate_of:
            # keep the representative of the group; pHash alone never removes the whole group
            drops.append(Drop(name, "duplicate", f"duplicate_of {duplicate_of}"))
            continue

        blur = float((row.get("blur") or {}).get("laplacian_var") or 0.0)
        if blur < blur_min:
            drops.append(Drop(name, "blurry", f"laplacian {blur:.1f} < {blur_min}"))
            continue

        clip = float((row.get("exposure") or {}).get("clip_fraction") or 0.0)
        if clip_max > 0 and clip > clip_max:
            drops.append(Drop(name, "exposure", f"clipped fraction {clip:.3f} > {clip_max}"))
            continue

    return drops


PREPROCESS_OWNED_REASONS = frozenset(
    {"no_mask", "blurry", "duplicate", "tiny_object", "mask_too_large", "exposure", "low_overlap"}
)


def reset_preprocess_drops(index: Index) -> int:
    """Recompute from scratch: undo drops a previous preprocess run applied.

    ``preprocess`` persists its decisions in ``index.json``, so without this a re-run would see its
    own previous drops as input and could never recover a view (observed on Ignatius: the second run
    kept 4 usable views out of 9). Reasons owned by other stages are left alone.
    """
    restored = 0
    for view in index.views:
        if not view.active and view.drop_reason in PREPROCESS_OWNED_REASONS:
            view.active = True
            view.drop_reason = None
            restored += 1
    return restored


def apply_drops(index: Index, drops: list[Drop]) -> list[Drop]:
    """Deactivate the surviving views with the given reasons; returns the applied drops."""
    applied: list[Drop] = []
    for drop in drops:
        view = index.by_name(drop.image_name)
        if view is None or not view.active:
            continue
        view.active = False
        view.drop_reason = drop.reason
        applied.append(drop)
    return applied
