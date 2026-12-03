"""Held-out exclusion: views-file, exclusive-lock read check, and usage verification.

PROTOCOL.md §3.2–§3.4. The pipeline's interface is:

- config ``run.exclude_views: [<image_name>, ...]``
- CLI ``--views-file <path>`` (one image name per line, ``#`` comments)
- ``cameras`` ignores it and registers all original images; ``segment``, ``preprocess``,
  ``reconstruct``, ``isolate`` and ``export`` honour it and never read an excluded view's image or mask.

Three checks, all mechanical (L1 declaration, L2 effectiveness, L3 no-read). L3 is decisive: the
excluded files are locked with an exclusive Windows lock while the downstream stages run, so *any*
read attempt fails with ``PermissionError`` instead of silently contributing geometry.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

HONOURING_STAGES = ("segment", "preprocess", "reconstruct", "isolate", "export")
STAGE_KEYS = ("cameras",) + HONOURING_STAGES

#: `run_manifest.json` stage keys are exactly these (ARCHITECTURE.md §5.2 item 5).


def _base(name: str) -> str:
    """The exclusion unit is the basename (`image_name`), never an integer view_id."""
    return str(name).replace("\\", "/").rsplit("/", 1)[-1]


def _names(values) -> set[str]:
    return {_base(v) for v in (values or []) if v}


def _same(a: set[str], b: set[str]) -> bool:
    return a == b


def _strip_sha(value) -> str | None:
    if not value:
        return None
    text = str(value)
    return text.split(":", 1)[1] if text.startswith("sha256:") else text


class LockUnsupported(RuntimeError):
    """Exclusive-lock read check is only implemented on Windows."""


def write_views_file(path: Path, image_names: list[str], note: str = "") -> str:
    """Write the ``--views-file`` payload. Returns its sha256 for the run record."""
    import hashlib

    lines = [
        "# obj3d benchmark held-out exclusion list (PROTOCOL.md §3.2)",
        f"# {note}" if note else "# one image name per line; lines starting with # are ignored",
        "# consumers: segment, preprocess, reconstruct, isolate, export (NOT cameras)",
    ]
    lines.extend(sorted(image_names, key=lambda s: s.encode("utf-8")))
    body = "\n".join(lines) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(body, encoding="utf-8", newline="\n")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def read_usage(output_root: Path) -> tuple[dict, list[str]]:
    """Read the effective per-view usage. Prefers output/run_manifest.json, falls back to stats.json."""
    output_root = Path(output_root)
    notes: list[str] = []
    manifest = output_root / "run_manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        return ({"source": "run_manifest.json",
                 "run_id": data.get("run_id"),
                 "declared_excluded": data.get("views", {}).get("excluded"),
                 "stages": data.get("stages", {})}, notes)
    notes.append("run_manifest.json absent: fell back to per-stage stats.json")
    stages: dict[str, dict] = {}
    candidates = list(output_root.glob("*/stats*.json")) + list(
        output_root.glob("reconstructions/*/stats*.json"))
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            notes.append(f"unreadable {path.relative_to(output_root).as_posix()}: {exc}")
            continue
        stage = data.get("stage") or path.parent.name
        if "views_used" in data:
            stages.setdefault(stage, {}).update(
                {"views_used": data.get("views_used"),
                 "views_excluded": data.get("views_excluded", []),
                 "stats_path": path.relative_to(output_root).as_posix()})
    if not stages:
        notes.append("no stats.json with 'views_used' found: declaration check cannot pass")
    return ({"source": "stats.json", "run_id": None, "declared_excluded": None,
             "stages": stages}, notes)


def check_declared(usage: dict, excluded: list[str]) -> list[str]:
    """L1: no honouring stage may report an excluded view as used or excluded-by-someone-else."""
    problems: list[str] = []
    ex = _names(excluded)
    if usage.get("declared_excluded") is not None:
        got = _names(usage["declared_excluded"])
        if not _same(got, ex):
            problems.append(
                f"run_manifest views.excluded={sorted(got)} != split held-out={sorted(ex)}")
    stages = usage.get("stages") or {}
    for stage in HONOURING_STAGES:
        info = stages.get(stage)
        if not info:
            problems.append(f"stage '{stage}' reported no per-view usage (cannot verify exclusion)")
            continue
        used = _names(info.get("views_used"))
        leaked = sorted(used & ex)
        if leaked:
            problems.append(f"stage '{stage}' reports held-out views as used: {leaked[:5]}"
                            + (f" (+{len(leaked) - 5} more)" if len(leaked) > 5 else ""))
        if info.get("views_excluded") is not None:
            got = _names(info["views_excluded"])
            if not _same(got, ex):
                problems.append(f"stage '{stage}' views_excluded={sorted(got)} != split "
                                f"held-out={sorted(ex)}")
    cameras = stages.get("cameras")
    if cameras:
        if not ex <= _names(cameras.get("views_used")):
            problems.append("stage 'cameras' does not report the held-out views as used "
                            "(it must ignore run.exclude_views)")
        cam_ex = _names(cameras.get("views_excluded"))
        if cam_ex:
            problems.append(f"'cameras.views_excluded' must be empty, got {sorted(cam_ex)}")
    return problems


def read_viewset(output_root: Path) -> dict:
    """`output/datasets/viewset.json`: the resolved downstream view set (ARCHITECTURE.md §7.2)."""
    path = Path(output_root) / "datasets" / "viewset.json"
    info = {"path": path.as_posix(), "present": path.is_file(), "excluded": None,
            "views_file_sha256": None, "notes": []}
    if not path.is_file():
        return info
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        info["notes"].append(f"unreadable: {exc}")
        return info
    names: set[str] = set()
    if isinstance(data.get("excluded"), list):
        names |= {_base(x) for x in data["excluded"]}
    for view in data.get("views", []) or []:
        if not isinstance(view, dict):
            continue
        is_excluded = view.get("excluded") is True or view.get("drop_reason") == "held_out"
        if is_excluded and view.get("image_name"):
            names.add(_base(view["image_name"]))
    info["excluded"] = sorted(names)
    info["views_file_sha256"] = _strip_sha(data.get("views_file_sha256"))
    if not names and not isinstance(data.get("excluded"), list):
        info["notes"].append("no 'excluded' list and no excluded views[] rows recognised")
    return info


def check_viewset(viewset: dict, excluded: list[str],
                  views_file_sha256: str | None) -> tuple[list[str], list[str]]:
    """Returns (problems, notes). A sha mismatch is a note: the contract does not pin the preimage
    (raw file bytes vs canonical name list), so only the *set* is normative."""
    if not viewset.get("present"):
        return [], []
    problems: list[str] = []
    notes: list[str] = []
    got = set(viewset.get("excluded") or [])
    if not _same(got, _names(excluded)):
        problems.append(f"datasets/viewset.json excluded={sorted(got)} != split "
                        f"held-out={sorted(_names(excluded))}")
    recorded = viewset.get("views_file_sha256")
    if recorded and views_file_sha256 and recorded != views_file_sha256:
        notes.append(f"viewset views_file_sha256={recorded[:12]}… differs from the harness "
                     f"views-file sha256={views_file_sha256[:12]}… (informational; the excluded set "
                     f"is what is enforced)")
    return problems, notes


def read_mask_rows(output_root: Path) -> dict:
    """`output/masks/masks.json` views[] keyed by image_name (ARCHITECTURE.md §2.3)."""
    path = Path(output_root) / "masks" / "masks.json"
    info = {"path": path.as_posix(), "present": path.is_file(), "rows": {}, "notes": []}
    if not path.is_file():
        return info
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        info["notes"].append(f"unreadable: {exc}")
        return info
    for view in data.get("views", []) or []:
        if isinstance(view, dict) and view.get("image_name"):
            info["rows"][_base(view["image_name"])] = view
    if not info["rows"]:
        info["notes"].append("masks.json has no views[] rows")
    return info


def check_mask_drop(masks: dict, excluded: list[str]) -> list[str]:
    """Held-out rows must be `drop_reason: "held_out"`, `mask_path: null`, `mask_state: null`."""
    if not masks.get("present") or not masks["rows"]:
        return []
    problems: list[str] = []
    for name in sorted(_names(excluded)):
        row = masks["rows"].get(name)
        if row is None:
            problems.append(f"masks.json has no row for held-out view '{name}' (contract: a "
                            f"held_out row must exist)")
            continue
        if row.get("drop_reason") != "held_out":
            problems.append(f"masks.json row '{name}' has drop_reason={row.get('drop_reason')!r}, "
                            f"expected 'held_out'")
        if row.get("mask_path") is not None:
            problems.append(f"masks.json row '{name}' has mask_path={row.get('mask_path')!r}, "
                            f"expected null")
        if row.get("mask_state") is not None:
            problems.append(f"masks.json row '{name}' has mask_state={row.get('mask_state')!r}, "
                            f"expected null")
    return problems


class ExclusiveLocks:
    """Hold exclusive byte-range locks so any read by another process raises PermissionError.

    Windows-only by design: the protocol's target machine is Windows, and a half-working POSIX
    emulation would be a fake check. On other platforms ``LockUnsupported`` is raised and recorded.
    """

    def __init__(self, paths: list[Path]) -> None:
        self.paths = [Path(p) for p in paths]
        self.held: list[tuple[int, int]] = []  # (fd, nbytes)
        self.locked: list[str] = []
        self.failures: list[str] = []

    def acquire(self) -> "ExclusiveLocks":
        if os.name != "nt":
            raise LockUnsupported("exclusive read-check requires Windows (msvcrt.locking)")
        import msvcrt

        for path in self.paths:
            try:
                size = max(path.stat().st_size, 1)
                fd = os.open(str(path), os.O_RDWR)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, size)
                self.held.append((fd, size))
                self.locked.append(str(path))
            except OSError as exc:
                self.failures.append(f"{path}: {exc}")
        if self.failures:
            self.release()
            raise OSError("could not lock every held-out file: " + "; ".join(self.failures[:3]))
        return self

    def release(self) -> None:
        if os.name != "nt":
            return
        import msvcrt

        for fd, size in self.held:
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, size)
            except OSError:
                pass
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.held = []

    def __enter__(self) -> "ExclusiveLocks":
        return self.acquire()

    def __exit__(self, *exc_info) -> None:
        self.release()


def read_stage_status(output_root: Path) -> dict:
    """`{stage: {status, skipped, runtime_s, stats_path}}` from the flat tree's per-stage stats.json.

    L3 uses this to prove the stages actually executed : a cache hit means the leak check
    opened nothing and therefore proves nothing.
    """
    output_root = Path(output_root)
    found: dict[str, dict] = {}
    candidates = list(output_root.glob("*/stats*.json")) + list(
        output_root.glob("reconstructions/*/stats*.json"))
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        stage = data.get("stage") or path.parent.name
        found[stage] = {
            "status": data.get("status"),
            "skipped": data.get("skipped"),
            "runtime_s": data.get("runtime_s"),
            "cache_key": data.get("cache_key"),
            "stats_path": path.relative_to(output_root).as_posix(),
        }
    return found


def check_stages_ran(output_root: Path, stages: tuple[str, ...]) -> tuple[list[str], dict]:
    """Every stage in `stages` must have executed. Skipped/cached/failed is a failure, never a pass."""
    status = read_stage_status(output_root)
    problems: list[str] = []
    for stage in stages:
        info = status.get(stage)
        if not info:
            problems.append(f"stage '{stage}' wrote no stats.json under {Path(output_root).name}: "
                            f"cannot prove it executed")
            continue
        state = str(info.get("status") or "").lower()
        if info.get("skipped") is True or state in {"skipped", "cached", "cache_hit"}:
            problems.append(f"stage '{stage}' was SKIPPED (cache hit): L3 proves nothing unless every "
                            f"honouring stage executes")
        elif state and state not in {"ok"}:
            problems.append(f"stage '{stage}' reported status={info.get('status')!r}")
    return problems, status


def rehydrate(snapshot_dir: Path, work_dir: Path) -> Path:
    """Copy a run snapshot into a writable working root so L3 never touches the live tree (R3)."""
    import shutil

    snapshot_dir, work_dir = Path(snapshot_dir).resolve(), Path(work_dir).resolve()
    if snapshot_dir == work_dir or snapshot_dir in work_dir.parents or work_dir in snapshot_dir.parents:
        raise ValueError(f"refusing to rehydrate {snapshot_dir} into {work_dir}: paths overlap")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    shutil.copytree(snapshot_dir, work_dir)
    return work_dir


def read_error_signature(text: str) -> list[str]:
    """Lines that prove a read of a locked/corrupt excluded file was attempted."""
    needles = ("PermissionError", "Permission denied", "Errno 13", "WinError 32",
               "being used by another process", "LOCK_VIOLATION", "cannot identify image file")
    return [line for line in text.splitlines() if any(n in line for n in needles)]
