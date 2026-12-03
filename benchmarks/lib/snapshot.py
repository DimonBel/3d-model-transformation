"""Per-run artefact snapshot + SHA-256 manifest (PROTOCOL.md §7.3).

The pipeline writes one flat tree (`docs/ARCHITECTURE.md` §2.1). The harness owns run isolation: after every
cell it copies the *declared* artefacts into ``output/benchmarks/runs/<run_id>/`` and records a hash
per file. A result without a snapshot hash is invalid, because a later cell overwrites the flat tree.

Only declared artefacts are copied. Caches and scratch (``work/**``, ``colmap.db``, undistorted
images) are excluded but their on-disk size is recorded, so disk usage stays auditable.
"""

from __future__ import annotations

import fnmatch
import hashlib
import shutil
from pathlib import Path

#: Glob patterns (relative to the flat output tree) that are part of a run's evidence.
#: `run_manifest.json` is included because the leak check must read the *recorded* manifest, not the live
#: one: after a second cell the flat tree holds the second cell's evidence.
DECLARED_PATTERNS = (
    "run_manifest.json",
    "datasets/*.json",
    "detections/*.json",
    "detections/*.jpg",
    "masks/*.png",
    "masks/*.json",
    "cameras/*.json",
    "cameras/sparse/*/*.bin",
    "pointclouds/*.ply",
    "pointclouds/*.json",
    "reconstructions/*/*.json",
    "reconstructions/*/*.ply",
    "reconstructions/*/*.obj",
    "reconstructions/*/*.mtl",
    "reconstructions/*/textures/*",
    "reconstructions/*/textures/**/*",
    "final/*",
)

#: Present but never copied: caches, scratch and huge intermediates. Sizes are recorded instead.
NOT_SNAPSHOTTED = (
    "cameras/colmap.db",
    "cameras/logs",
    "reconstructions/*/work",
    "masks/segmented",
    "datasets/images_undistorted",
    "datasets/masks_undistorted",
    "logs",
    ".cache",
)

#: A run is invalid if any of these is missing after a cell (PROTOCOL.md §8 G5/G5b/G12).
#: The final-artefact contract is `docs/ARCHITECTURE.md` §2.2: all six declared
#: files are required, not just the GLB and metadata.
REQUIRED = (
    "run_manifest.json",
    "datasets/manifest.json",
    "datasets/index.json",
    "datasets/viewset.json",
    "detections/identity.json",
    "masks/masks.json",
    "cameras/camera_models.json",
    "cameras/report.json",
    "final/object.glb",
    "final/object.obj",
    "final/object.mtl",
    "final/object.ply",
    "final/metadata.json",
    "final/evaluation.json",
)

#: Required *patterns*: at least one file must match (textures are per-material in the atlas).
REQUIRED_PATTERNS = ("final/object_texture*.png",)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _declared_files(output_root: Path) -> list[Path]:
    seen: dict[Path, None] = {}
    for pattern in DECLARED_PATTERNS:
        for path in sorted(output_root.glob(pattern)):
            if path.is_file() and not path.name.startswith(".tmp"):
                seen.setdefault(path, None)
    return sorted(seen, key=lambda p: p.relative_to(output_root).as_posix())


def _dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return 0


def excluded_report(output_root: Path) -> dict:
    out = {}
    for pattern in NOT_SNAPSHOTTED:
        total = 0
        for path in output_root.glob(pattern):
            total += _dir_size(path)
        if total:
            out[pattern] = total
    return out


def manifest_digest(files: dict[str, dict]) -> str:
    """One digest over `relpath:sha256` lines, sorted. Reproducible across machines."""
    blob = "\n".join(f"{rel}:{meta['sha256']}" for rel, meta in sorted(files.items()))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def take_snapshot(output_root: Path, dest: Path, overwrite: bool = False) -> dict:
    """Copy declared artefacts to `dest` and return the manifest. Copies, never moves."""
    output_root, dest = Path(output_root), Path(dest)
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"snapshot exists: {dest} (pass --overwrite-snapshot to replace)")
        shutil.rmtree(dest)  # otherwise a stale file from the previous run survives into the
        #                       new snapshot and can be mistaken for this run's evidence
    files: dict[str, dict] = {}
    total = 0
    for src in _declared_files(output_root):
        rel = src.relative_to(output_root).as_posix()
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        digest = sha256_file(target)
        size = target.stat().st_size
        total += size
        files[rel] = {"sha256": digest, "bytes": size}
    present = set(files)
    missing = [rel for rel in REQUIRED if rel not in present]
    for pattern in REQUIRED_PATTERNS:
        if not any(fnmatch.fnmatchcase(rel, pattern) for rel in present):
            missing.append(f"{pattern} (no match)")
    return {
        "snapshot_dir": dest.as_posix(),
        "files": files,
        "n_files": len(files),
        "total_bytes": total,
        "digest": manifest_digest(files),
        "missing_required": missing,
        "not_snapshotted_bytes": excluded_report(output_root),
    }


def verify(dest: Path, expected_digest: str | None = None) -> tuple[bool, list[str]]:
    """Recompute the manifest of an existing snapshot and check it is unchanged (R3).

    With `expected_digest`, a mismatch means the snapshot was tampered with or is incomplete — the
    leak check must refuse to draw conclusions from it.
    """
    dest = Path(dest)
    if not dest.is_dir():
        return False, [f"snapshot directory missing: {dest}"]
    files = {}
    for path in sorted(p for p in dest.rglob("*") if p.is_file()):
        rel = path.relative_to(dest).as_posix()
        files[rel] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    missing = [rel for rel in REQUIRED if rel not in files]
    for pattern in REQUIRED_PATTERNS:
        if not any(fnmatch.fnmatchcase(rel, pattern) for rel in files):
            missing.append(f"{pattern} (no match)")
    problems = [f"missing in snapshot: {rel}" for rel in missing]
    if expected_digest and manifest_digest(files) != expected_digest:
        problems.append(f"snapshot digest mismatch: {manifest_digest(files)[:12]}… != recorded "
                        f"{expected_digest[:12]}… (tampered or incomplete)")
    return (not problems), problems


def digest_of(dest: Path) -> str:
    files = {p.relative_to(dest).as_posix(): {"sha256": sha256_file(p)}
             for p in sorted(Path(dest).rglob("*")) if p.is_file()}
    return manifest_digest(files)
