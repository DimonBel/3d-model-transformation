"""Reconcile the downstream view set after a partial mask wave (R2).

The pipeline has one place where ``viewset.json`` is *created* (``preprocess``) and one place where
it is *updated* (here, after ``segment --changed-only``). Nothing else writes it, and no stage ever
flows back into ``cameras`` — that keeps the artefact DAG acyclic:

    ingest -> detect -> identity -> segment -> preprocess -> cameras -> identity_recheck
           -> segment(changed_only) -> [reconcile] -> reconstruct -> isolate -> export

The reconcile is deliberately a *recompute from artefacts*, not an incremental patch: it derives the
active/drop state of every view from ``masks.json`` and the existing viewset, so running it twice
gives the same answer (idempotent) and it cannot drift from the masks on disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..io.atomic import atomic_write_json, read_json
from ..io.index import Index

SCHEMA_VERSION = 1
USABLE = {"clean", "partial", "occluded"}
# Every preprocess-owned drop is sticky through the repair wave: a new mask does not make a
# blurry/duplicate/tiny view usable again. ``no_mask`` is the one exception - giving such a view
# a mask is exactly what the changed-only wave exists for. ``unregistered`` (cameras) is also
# sticky. ``identity_revoked`` is written by the wave itself.
STICKY_DROP_REASONS = frozenset(
    {
        "unregistered",
        "unreadable",
        "blurry",
        "duplicate",
        "tiny_object",
        "mask_too_large",
        "exposure",
        "low_overlap",
        "identity_revoked",
    }
)


def reconcile_viewset(output_root: Path, index: Index) -> dict[str, Any]:
    """Rewrite ``viewset.json`` + ``index.json`` from the current masks and exclusions.

    Returns a small summary (changed view names and counts) for the stage stats.
    """
    output_root = Path(output_root)
    viewset_path = output_root / "datasets" / "viewset.json"
    masks_path = output_root / "masks" / "masks.json"
    if not viewset_path.is_file():
        return {"updated": False, "reason": "viewset.json does not exist yet (preprocess has not run)"}
    if not masks_path.is_file():
        return {"updated": False, "reason": "masks.json does not exist yet"}

    viewset = read_json(viewset_path)
    masks = read_json(masks_path)
    rows = {row["image_name"]: row for row in viewset.get("views", [])}
    mask_rows = {row["image_name"]: row for row in masks.get("views", [])}
    excluded = {name for name, row in rows.items() if row.get("excluded")}

    changed: list[str] = []
    for view in index.views:
        name = view.image_name
        row = rows.get(name)
        if row is None:  # pragma: no cover - index/viewset must cover the same views
            continue
        if name in excluded:
            new_active, new_reason = row.get("active", True), "held_out"
        else:
            mask = mask_rows.get(name) or {}
            state = mask.get("mask_state")
            has_mask = bool(mask.get("mask_path")) and state in USABLE
            # Drops are sticky until the stage that owns them says otherwise. ``no_mask`` is not
            # sticky: a mask added by the repair wave is the reason the view can become usable.
            previous = [row.get("drop_reason"), view.drop_reason]
            sticky = "unregistered" if "unregistered" in previous else next(
                (str(reason) for reason in previous if reason in STICKY_DROP_REASONS), None
            )
            if sticky is not None:
                new_active, new_reason = False, sticky
            elif has_mask:
                new_active, new_reason = True, None
            else:
                new_active, new_reason = False, str(mask.get("drop_reason") or "no_mask")

        if bool(row.get("active")) != new_active or row.get("drop_reason") != new_reason:
            changed.append(name)
        row["active"] = new_active
        row["drop_reason"] = new_reason
        row["mask_state"] = (mask_rows.get(name) or {}).get("mask_state")

        index_view = index.by_name(name)
        if index_view is not None:
            index_view.active = bool(new_active)
            index_view.drop_reason = None if new_active else new_reason
            index_view.mask_state = row["mask_state"]
            if (mask_rows.get(name) or {}).get("mask_path"):
                index_view.mask = mask_rows[name]["mask_path"]

    drop_counts: dict[str, int] = {}
    for row in rows.values():
        reason = row.get("drop_reason")
        if reason:
            drop_counts[reason] = drop_counts.get(reason, 0) + 1
    usable = [name for name, row in rows.items() if row.get("active") and not row.get("excluded")]
    viewset["counts"] = {
        "total": len(rows),
        "active": sum(1 for row in rows.values() if row.get("active")),
        "excluded": len(excluded),
        "usable": len(usable),
        "dropped": drop_counts,
    }
    viewset["reconciled"] = {"schema_version": SCHEMA_VERSION, "changed": len(changed)}
    atomic_write_json(viewset_path, viewset)
    index.save(output_root / "datasets" / "index.json")
    return {
        "updated": True,
        "changed": changed,
        "counts": viewset["counts"],
    }
