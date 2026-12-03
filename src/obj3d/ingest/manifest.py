"""Build the ``manifest.json`` payload from per-image records.

The manifest is the provenance record: one entry per discovered file, including the ones that
were rejected and why. ``index.json`` (see ``obj3d.io.index``) is the *view table* consumed by
later stages; the manifest is the *audit trail*.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = 1


def build_manifest(
    *,
    dataset: str,
    source_root: Path,
    params: Mapping[str, Any],
    config_hash: str,
    records: Iterable[Mapping[str, Any]],
    created_at: str,
) -> dict[str, Any]:
    images = [dict(r) for r in records]
    used = [r for r in images if r.get("status") == "ok"]
    rejected = [r for r in images if r.get("status") != "ok"]
    duplicate_groups = {r["duplicate_group"] for r in used if r.get("duplicate_group") is not None}
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "source_root": str(source_root),
        "created_at": created_at,
        "config_hash": config_hash,
        "params": dict(params),
        "counts": {
            "discovered": len(images),
            "used": len(used),
            "rejected": len(rejected),
            # Number of distinct pHash groups, including singletons (every kept image carries a
            # group id). "duplicate_groups" names the groups, not the redundant files.
            "duplicate_groups": len(duplicate_groups),
            # Number of redundant files: rows whose pixels duplicate an earlier, kept image.
            "duplicates": sum(1 for r in used if r.get("duplicate_of")),
            "blurry_advisory": sum(1 for r in used if r.get("quality_reason") == "blurry"),
            "with_focal_prior": sum(1 for r in used if r.get("focal_prior_px")),
        },
        "images": images,
    }


def manifest_summary(manifest: Mapping[str, Any]) -> dict[str, Any]:
    counts = dict(manifest.get("counts", {}))
    images = manifest.get("images", [])
    if images:
        counts["widths"] = sorted({int(r["width"]) for r in images if r.get("width")})
        counts["heights"] = sorted({int(r["height"]) for r in images if r.get("height")})
    return counts
