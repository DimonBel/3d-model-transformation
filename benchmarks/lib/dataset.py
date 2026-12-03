"""Dataset registry and per-scene discovery (PROTOCOL.md §2, §3.1, §3.5).

One normative layout rule per dataset kind:

- ``user``   — ``data/<scene>/**`` photos; the scene root may hold images directly or one level of
  subdirectories (a photographer's folder), nothing deeper.
- ``public`` — a scan resolves to its ``images/`` directory only (e.g. ``dtu/scan_a/images``). Masks,
  depth maps and calibration live in sibling directories and must never be discovered as views.

A scene that contains mask-like or depth-like image files is **rejected**, not silently filtered: a
split that mixes a mask PNG into the view list has a meaningless fingerprint.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .splits import IMAGE_EXTS

#: Files that are never views and are tolerated in any folder (OS junk), recorded as ignored.
IGNORABLE_NAMES = frozenset({"thumbs.db", "desktop.ini", ".ds_store", "ehthumbs.db"})

#: Image filenames that mean "this is a mask / depth / normal / segmentation map, not a photo".
_MASKY = re.compile(
    r"(^|[_\-. ])(mask|masks|depth|depthmap|disp|disparity|normal|normals|seg|segmentation)"
    r"([_\-. ]|$)",
    re.IGNORECASE,
)

KINDS = ("user", "public")


class DatasetError(Exception):
    """A dataset cannot be used. ``code`` is ``skip`` (absent/unapproved) or ``invalid`` (mis-laid-out)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Discovery:
    dataset_id: str
    scene_id: str
    root: Path
    names: list[str] = field(default_factory=list)  # relpaths, normative sort order
    ignored: list[str] = field(default_factory=list)
    layout: str = ""


def load_registry(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        data = json.load(fh)
    datasets = data.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError(f"{path}: 'datasets' must be a non-empty list")
    seen = set()
    for entry in datasets:
        for key in ("id", "kind", "scene_roots", "gt_geometry", "approved"):
            if key not in entry:
                raise ValueError(f"{path}: dataset missing '{key}': {entry.get('id')!r}")
        if entry["id"] in seen:
            raise ValueError(f"{path}: duplicate dataset id {entry['id']!r}")
        seen.add(entry["id"])
        if entry["kind"] not in KINDS:
            raise ValueError(f"{entry['id']}: kind must be one of {KINDS}, got {entry['kind']!r}")
        roots = entry["scene_roots"]
        if not isinstance(roots, dict):
            raise ValueError(f"{entry['id']}: 'scene_roots' must be an object (may be empty until "
                             f"the archive layout is verified)")
        for scene_id, root in roots.items():
            if not isinstance(root, str):
                raise ValueError(f"{entry['id']}.scene_roots[{scene_id!r}] must be a string path")
        if entry["approved"] and entry.get("download_gb_estimate", 0) > 5 and not entry.get("approval"):
            raise ValueError(f"{entry['id']}: >5 GB download without a recorded approval object")
    return data


def find_entry(registry: dict, dataset_id: str) -> dict:
    for entry in registry["datasets"]:
        if entry["id"] == dataset_id:
            return entry
    raise DatasetError("invalid", f"unknown dataset id {dataset_id!r}")


def _is_masky(name: str) -> bool:
    return bool(_MASKY.search(name))


def _scene_error(dataset_id: str, scene_id: str, problems: list[str]) -> DatasetError:
    head = f"{dataset_id}/{scene_id}: "
    return DatasetError("invalid", head + "; ".join(problems))


def discover_scene(
    dataset_id: str,
    scene_id: str,
    scene_root: Path,
    kind: str,
    images_dir_name: str = "images",
) -> Discovery:
    """Discover view images for one scene, enforcing that scene's layout rule."""
    root = Path(scene_root)
    if not root.exists():
        raise DatasetError("skip", f"{dataset_id}/{scene_id}: root missing ({root})")
    if not root.is_dir():
        raise DatasetError("invalid", f"{dataset_id}/{scene_id}: root is not a directory ({root})")

    disc = Discovery(dataset_id=dataset_id, scene_id=scene_id, root=root)
    problems: list[str] = []
    mask_like: list[str] = []

    def classify(path: Path, rel: str) -> bool:
        """Return True if `path` is a view. Record mask-like and ignored files."""
        name = path.name
        if name.lower() in IGNORABLE_NAMES:
            disc.ignored.append(rel)
            return False
        if _is_masky(name):
            if path.suffix.lower() in IMAGE_EXTS:
                mask_like.append(rel)
            return False
        if path.suffix.lower() not in IMAGE_EXTS:
            return False
        return True

    if kind == "public":
        if root.name.lower() != images_dir_name.lower():
            raise _scene_error(dataset_id, scene_id, [
                f"public scene root must be the scan's '{images_dir_name}/' directory, "
                f"got '{root.name}' ({root})"])
        for child in sorted(root.iterdir(), key=lambda p: p.name.encode("utf-8")):
            if child.is_dir():
                problems.append(f"subdirectory '{child.name}' inside the images directory")
                continue
            if classify(child, child.name):
                disc.names.append(child.name)
            elif child.suffix.lower() not in IMAGE_EXTS and child.name.lower() not in IGNORABLE_NAMES:
                problems.append(f"non-image file '{child.name}' in the images directory")
        disc.layout = f"public: <scan>/{images_dir_name}/*.[{'|'.join(sorted(e[1:] for e in IMAGE_EXTS))}]"
    else:
        for child in sorted(root.iterdir(), key=lambda p: p.name.encode("utf-8")):
            if child.is_file():
                if classify(child, child.name):
                    disc.names.append(child.name)
            elif child.is_dir():
                if _is_masky(child.name):
                    problems.append(f"directory '{child.name}' looks like masks/depth, not photos")
                    continue
                for sub in sorted(child.iterdir(), key=lambda p: p.name.encode("utf-8")):
                    rel = f"{child.name}/{sub.name}"
                    if sub.is_dir():
                        problems.append(f"nesting deeper than one level at '{rel}'")
                        continue
                    if classify(sub, rel):
                        disc.names.append(rel)
        disc.layout = "user: <scene>/images + one level of subdirectories"

    if mask_like:
        problems.append(
            "mask-like image files discovered as views: " + ", ".join(sorted(mask_like)[:5])
            + (f" (+{len(mask_like) - 5} more)" if len(mask_like) > 5 else ""))
    if not disc.names:
        problems.append("no view images found")
    if problems:
        raise _scene_error(dataset_id, scene_id, problems)
    return disc


def inspect(entry: dict, scene_root: Path) -> dict:
    """Non-raising state for `discover`: usable, or the exact reason it is not."""
    state = {"dataset_id": entry["id"], "scene_id": None, "root": str(scene_root),
             "kind": entry["kind"], "approved": entry["approved"], "usable": False,
             "n_images": 0, "reason": "", "ignored": [], "layout": ""}
    if not entry["approved"]:
        state["reason"] = "not approved (see datasets.json)"
        return state
    try:
        disc = discover_scene(entry["id"], Path(scene_root).name, scene_root, entry["kind"],
                              entry.get("images_dir_name", "images"))
    except DatasetError as exc:
        state["reason"] = str(exc)
        state["reason_code"] = exc.code
        return state
    state.update(usable=True, n_images=len(disc.names), ignored=disc.ignored, layout=disc.layout,
                 scene_id=disc.scene_id)
    return state
