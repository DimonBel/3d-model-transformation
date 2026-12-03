"""Cross-artefact consistency checks (ARCHITECTURE.md §4, enforcement paragraph).

Runs at the start of every stage after ``ingest``. It only inspects files that exist, so it is
useful as early as iteration 1a (index + manifest only) and becomes stricter as stages land.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..errors import StageError
from .atomic import read_json
from .images import oriented_size
from .index import Index

VALID_ACTIVE_STATES = {"clean", "partial", "occluded"}


def _problems_for_index(index: Index, output_root: Path, *, require_masks: bool) -> list[str]:
    problems: list[str] = []
    try:
        index.assert_invariants()
    except ValueError as exc:
        problems.append(str(exc))
        return problems

    masks_path = output_root / "masks" / "masks.json"
    if masks_path.is_file():
        masks = read_json(masks_path)
        rows = {row["image_name"]: row for row in masks.get("views", [])}
        for view in index.views:
            row = rows.get(view.image_name)
            if row is None:
                problems.append(f"masks.json has no row for view '{view.image_name}'")
                continue
            state = row.get("mask_state")
            reason = row.get("drop_reason")
            if reason == "held_out":
                continue
            if require_masks and view.active and state not in VALID_ACTIVE_STATES:
                problems.append(
                    f"active view '{view.image_name}' has mask_state={state!r} "
                    f"(expected one of {sorted(VALID_ACTIVE_STATES)})"
                )
            if require_masks and state == "absent" and view.active:
                problems.append(f"absent view '{view.image_name}' is still active")
            mask_file = row.get("mask_path")
            if mask_file:
                path = output_root / mask_file
                if not path.is_file():
                    problems.append(f"mask file missing: {mask_file}")
                else:
                    try:
                        from .images import load_gray_small  # local import: avoid cost

                        arr = load_gray_small(path, max(view.width, view.height), apply_exif=False)
                        if (arr.shape[1], arr.shape[0]) != (view.width, view.height):
                            problems.append(
                                f"mask '{mask_file}' is {arr.shape[1]}x{arr.shape[0]}, "
                                f"image is {view.width}x{view.height}"
                            )
                    except Exception as exc:  # pragma: no cover - corrupt mask files
                        problems.append(f"mask '{mask_file}' unreadable: {exc}")

    for name, rel in (
        ("detections/candidates.json", "candidates"),
        ("detections/identity.json", "identity"),
    ):
        path = output_root / name
        if not path.is_file():
            continue
        data = read_json(path)
        rows = data.get("candidates") or data.get("views") or []
        for row in rows:
            image_name = row.get("image_name")
            if image_name and index.by_name(image_name) is None:
                problems.append(f"{rel}.json references unknown view '{image_name}'")

    cameras_path = output_root / "cameras" / "camera_models.json"
    if cameras_path.is_file():
        cameras = read_json(cameras_path)
        for row in cameras.get("views", []):
            k = np.asarray(row.get("K"), dtype=np.float64)
            if k.shape != (3, 3):
                problems.append(f"camera_models.json: K is not 3x3 for '{row.get('image_name')}'")
                continue
            if not (k[0, 0] > 0 and k[1, 1] > 0):
                problems.append(f"camera_models.json: non-positive focal length for '{row.get('image_name')}'")
            view = index.by_name(str(row.get("image_name")))
            if view and (int(row.get("width", -1)), int(row.get("height", -1))) != (
                view.width,
                view.height,
            ):
                problems.append(
                    f"camera_models.json: size mismatch for '{row.get('image_name')}' "
                    f"({row.get('width')}x{row.get('height')} vs {view.width}x{view.height})"
                )

    viewset_path = output_root / "datasets" / "viewset.json"
    if viewset_path.is_file():
        viewset = read_json(viewset_path)
        for row in viewset.get("views", []):
            if row.get("excluded") and row.get("active_in_index", True):
                # excluded views must not be listed as usable downstream
                if not row.get("drop_reason") == "held_out":
                    problems.append(
                        f"viewset.json: excluded view '{row.get('image_name')}' lacks drop_reason held_out"
                    )
    return problems


def check_consistency(
    output_root: Path | str,
    *,
    index_path: Path | None = None,
    require_masks: bool = False,
) -> list[str]:
    """Return a list of problems. Empty list == consistent.

    ``require_masks`` enforces the post-``preprocess`` state: every active view has a usable mask
    and no ABSENT view is active. Stages that run *before* preprocess (segment itself) call with
    ``require_masks=False`` because the deactivation belongs to preprocess (§2.3).
    """
    output_root = Path(output_root)
    index_path = Path(index_path or (output_root / "datasets" / "index.json"))
    if not index_path.is_file():
        return [f"index.json missing at {index_path}"]
    index = Index.load(index_path)
    return _problems_for_index(index, output_root, require_masks=require_masks)


def assert_consistent(
    output_root: Path | str, *, index_path: Path | None = None, require_masks: bool = False
) -> None:
    problems = check_consistency(output_root, index_path=index_path, require_masks=require_masks)
    if problems:
        raise StageError(
            "cross-artefact consistency check failed",
            detail="; ".join(problems[:8]) + (f" (+{len(problems) - 8} more)" if len(problems) > 8 else ""),
        )


def index_covers(output_root: Path, index: Index) -> None:
    """Assert every *usable* manifest image has an index row and vice versa (ingest self-check).

    Rejected files stay in the manifest on purpose (they are the audit trail), so only rows with
    ``status == "ok"`` must appear in the index.
    """
    manifest_path = Path(output_root) / "datasets" / "manifest.json"
    if not manifest_path.is_file():
        raise StageError(f"manifest.json missing at {manifest_path}")
    manifest = read_json(manifest_path)
    names = {row["image_name"] for row in manifest.get("images", []) if row.get("status") == "ok"}
    index_names = set(index.names())
    missing = sorted(names - index_names)
    extra = sorted(index_names - names)
    if missing or extra:
        raise StageError(
            "manifest/index mismatch",
            detail=f"missing from index: {missing[:5]}; not in manifest: {extra[:5]}",
        )


def image_geometry(path: Path) -> tuple[int, int]:
    """Convenience wrapper used by tests and ingest."""
    return oriented_size(Path(path))
