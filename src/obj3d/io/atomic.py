"""Filesystem helpers: atomic writes and crash-safe directory swaps.

Every artefact that another stage may read is written through here, so a crash never leaves a
half-written JSON/GLB that a later run would happily consume.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    ensure_dir(path.parent)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> Path:
    text = json.dumps(obj, indent=indent, ensure_ascii=False, sort_keys=False)
    if not text.endswith("\n"):
        text += "\n"
    return atomic_write_text(path, text)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def replace_dir(tmp_dir: Path, target_dir: Path) -> Path:
    """Publish ``tmp_dir`` as ``target_dir`` with a rename, keeping the old one until it lands.

    Windows cannot rename onto an existing directory, so the previous target is moved aside
    first and removed only after the new one is in place. If anything raises, the old target
    is restored.
    """
    target_dir = Path(target_dir)
    tmp_dir = Path(tmp_dir)
    if not tmp_dir.is_dir():
        raise FileNotFoundError(f"staging directory does not exist: {tmp_dir}")
    old = target_dir.with_name(f".{target_dir.name}.old-{os.getpid()}")
    had_old = target_dir.exists()
    if had_old:
        if old.exists():
            shutil.rmtree(old)
        os.replace(target_dir, old)
    try:
        os.replace(tmp_dir, target_dir)
    except OSError:
        if had_old and not target_dir.exists():
            os.replace(old, target_dir)
        raise
    if had_old and old.exists():
        shutil.rmtree(old, ignore_errors=True)
    return target_dir
