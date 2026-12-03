"""Normative split definition for obj3d benchmarks (PROTOCOL.md §3.1).

This module is the reference implementation: two people running it on the same dataset
directory MUST get the same train/held-out split. Do not change it without amending
benchmarks/PROTOCOL.md §12 and re-running every affected row.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

# Image extensions considered dataset views (case-insensitive).
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"})

# Held-out rule: every 8th view starting at index 7.
HELD_OUT_MOD = 8
HELD_OUT_START = 7

MIN_VIEWS = 4  # below this a dataset is invalid (exit code 3)


class InvalidDataset(ValueError):
    """Dataset cannot be split (too few views)."""


def sort_key(relpath: str) -> bytes:
    """UTF-8 byte order, so locale and NTFS case-insensitivity cannot change the split."""
    return relpath.encode("utf-8")


def held_out_indices(n_views: int) -> list[int]:
    """Indices held out for evaluation. Deterministic, documented, testable."""
    if n_views < MIN_VIEWS:
        raise InvalidDataset(f"{n_views} views < minimum {MIN_VIEWS}")
    idx = [i for i in range(n_views) if i % HELD_OUT_MOD == HELD_OUT_START]
    if not idx:  # n_views < 8: the last view is the only one that can be held out
        idx = [n_views - 1]
    return idx


def split_names(names: list[str]) -> list[tuple[int, str, str]]:
    """Return (index, relpath, role) rows in normative order."""
    ordered = sorted(names, key=sort_key)
    held = set(held_out_indices(len(ordered)))
    return [(i, name, "held_out" if i in held else "train") for i, name in enumerate(ordered)]


def split_rows_to_csv(rows: list[tuple[int, str, str]]) -> str:
    """CSV body (no trailing newline) for output/benchmarks/splits/<ds>__<scene>.split.csv."""
    out = ["index,filename,sha256_16,role"]
    for index, name, role in rows:
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
        out.append(f"{index},{name},{digest},{role}")
    return "\n".join(out)


def fingerprint(rows: list[tuple[int, str, str]]) -> str:
    """sha256 over `index:filename:role` in order. Two runs are comparable only if equal."""
    blob = "\n".join(f"{i}:{name}:{role}" for i, name, role in rows)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def image_name(relpath: str) -> str:
    """The pipeline's `image_name`: the basename, which is what a views-file lists."""
    return relpath.rsplit("/", 1)[-1]


def image_name_conflicts(rows: list[tuple[int, str, str]]) -> dict[str, list[str]]:
    """image_name -> relpaths, for names that occur more than once.

    A views-file addresses views by `image_name`, so two views sharing a basename make exclusion
    ambiguous. The dataset is rejected (exit 3) rather than guessed.
    """
    seen: dict[str, list[str]] = {}
    for _, relpath, _role in rows:
        seen.setdefault(image_name(relpath), []).append(relpath)
    return {name: paths for name, paths in seen.items() if len(paths) > 1}


def held_out_names(rows: list[tuple[int, str, str]]) -> list[str]:
    """image_names of the held-out views, sorted byte-wise (views-file payload)."""
    names = [image_name(relpath) for _i, relpath, role in rows if role == "held_out"]
    return sorted(names, key=lambda s: s.encode("utf-8"))
