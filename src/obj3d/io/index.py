"""``datasets/index.json`` — the single source of truth for view order (ARCHITECTURE.md §4).

Hard rules encoded here:
  * rows are append-only; nothing is ever deleted or reordered;
  * ``view_id`` is dense ``0..N-1`` in deterministic sorted-filename order;
  * filtering sets ``active: false`` plus a ``drop_reason``;
  * joins elsewhere use ``view_id`` / ``image_name``, never list positions.

One extra flag exists for the benchmark (review F2): ``excluded`` means "held out from the
downstream stages". It is *not* the same as ``active`` — the cameras stage still registers
excluded views, because SfM is shared infrastructure (PROTOCOL §3.2).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .atomic import atomic_write_json, read_json

SCHEMA_VERSION = 1

# Reason strings are a closed set so stats and reports stay comparable.
DROP_REASONS = (
    "no_mask",        # object not in this frame (F5)
    "held_out",       # benchmark exclusion (F2)
    "blurry",         # ingest/preprocess quality gate
    "duplicate",      # near-duplicate of an earlier view
    "tiny_object",    # mask too small to reconstruct
    "mask_too_large", # mask covers almost the whole frame (no object context)
    "exposure",       # clipped highlights/shadows
    "low_overlap",    # too few similar views (pHash proxy, preprocess)
    "unreadable",     # file could not be decoded
    "no_camera",      # SfM did not register this view
    "unregistered",   # alias used by the cameras stage for the same thing
    "user",           # manual exclusion
)


@dataclass(slots=True)
class View:
    view_id: int
    image_name: str
    image_path: str            # relative to the data root, POSIX separators
    width: int
    height: int
    sha256: str
    active: bool = True
    drop_reason: str | None = None
    excluded: bool = False
    quality: float = 1.0
    focal_prior_px: float | None = None
    mask: str | None = None
    mask_state: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "image_name": self.image_name,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "sha256": self.sha256,
            "active": self.active,
            "drop_reason": self.drop_reason,
            "excluded": self.excluded,
            "quality": self.quality,
            "focal_prior_px": self.focal_prior_px,
            "mask": self.mask,
            "mask_state": self.mask_state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "View":
        known = {f for f in cls.__slots__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(slots=True)
class Index:
    """In-memory ``index.json``. Mutations are explicit and validated on save."""

    dataset: str
    views: list[View] = field(default_factory=list)
    created_by: str = "ingest"
    updated_by: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    # ---- construction -------------------------------------------------------------
    @classmethod
    def build(
        cls,
        dataset: str,
        entries: Iterable[tuple[str, str, int, int, str, float | None]],
        *,
        created_by: str = "ingest",
    ) -> "Index":
        """``entries`` = (image_name, image_path, width, height, sha256, focal_prior_px)."""
        ordered = sorted(entries, key=lambda e: e[0].casefold())
        index = cls(dataset=dataset, created_by=created_by)
        for i, (name, rel, width, height, sha, focal) in enumerate(ordered):
            index.views.append(
                View(
                    view_id=i,
                    image_name=name,
                    image_path=rel,
                    width=int(width),
                    height=int(height),
                    sha256=sha,
                    focal_prior_px=focal,
                )
            )
        return index

    # ---- io -------------------------------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> "Index":
        data = read_json(Path(path))
        index = cls(
            dataset=data.get("dataset", ""),
            created_by=data.get("created_by", "ingest"),
            updated_by=list(data.get("updated_by", [])),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )
        index.views = [View.from_dict(row) for row in data.get("views", [])]
        return index

    def save(self, path: Path) -> Path:
        self.assert_invariants()
        return atomic_write_json(Path(path), self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset": self.dataset,
            "created_by": self.created_by,
            "updated_by": self.updated_by,
            "view_count": len(self.views),
            "active_count": sum(1 for v in self.views if v.active),
            "views": [v.to_dict() for v in self.views],
        }

    # ---- queries ---------------------------------------------------------------------
    @property
    def num_views(self) -> int:
        return len(self.views)

    def by_name(self, image_name: str) -> View | None:
        for view in self.views:
            if view.image_name == image_name:
                return view
        return None

    def active(self) -> list[View]:
        return [v for v in self.views if v.active]

    def effective(self, exclude: Iterable[str] = ()) -> list[View]:
        """Active views minus the held-out set, in view order (F2)."""
        exclude_set = set(exclude)
        return [v for v in self.active() if v.image_name not in exclude_set]

    def names(self) -> list[str]:
        return [v.image_name for v in self.views]

    # ---- mutation ---------------------------------------------------------------------
    def deactivate(self, image_name: str, reason: str) -> View:
        if reason not in DROP_REASONS:
            raise ValueError(f"unknown drop reason {reason!r}; known: {', '.join(DROP_REASONS)}")
        view = self.by_name(image_name)
        if view is None:
            raise KeyError(f"no view named {image_name!r}")
        view.active = False
        view.drop_reason = reason
        return view

    def mark_excluded(self, names: Iterable[str]) -> None:
        """Mark held-out views (F2).

        ``excluded`` is a *downstream* property: the cameras stage still registers these views,
        so ``active`` and ``drop_reason`` are deliberately left untouched here. The
        ``drop_reason: "held_out"`` lives in ``datasets/viewset.json`` and in ``masks.json``,
        not in the camera set.
        """
        wanted = set(names)
        unknown = sorted(wanted - set(self.names()))
        if unknown:
            raise KeyError(f"excluded views not in index: {', '.join(unknown[:5])}")
        for view in self.views:
            view.excluded = view.image_name in wanted

    def touch(self, stage: str) -> None:
        if stage not in self.updated_by:
            self.updated_by.append(stage)

    # ---- invariants -------------------------------------------------------------------
    def assert_invariants(self) -> None:
        names = self.names()
        if len(names) != len(set(names)):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate image_name in index: {', '.join(dupes[:5])}")
        for i, view in enumerate(self.views):
            if view.view_id != i:
                raise ValueError(
                    f"view_id must be dense 0..N-1 in view order: expected {i}, got {view.view_id}"
                )
            if view.width <= 0 or view.height <= 0:
                raise ValueError(f"view {view.view_id}: non-positive image size")
            if not view.active and not view.drop_reason:
                raise ValueError(f"view {view.view_id}: inactive without a drop_reason")
            if view.active and view.drop_reason is not None:
                # held-out views stay active (they are in the camera set); `excluded` marks them
                raise ValueError(
                    f"view {view.view_id}: active views must not carry drop_reason "
                    f"({view.drop_reason!r}); use `excluded` for held-out views"
                )

    def copy(self) -> "Index":
        return copy.deepcopy(self)
