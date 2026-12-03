r"""Download the P1 model weights into ``weights/`` and record provenance.

    .\.venv\Scripts\python scripts\fetch_weights.py            # all P1 models
    .\.venv\Scripts\python scripts\fetch_weights.py --list     # sizes only, no download

For each model this writes ``weights/<key>/`` (safetensors + configs only: the duplicated
``pytorch_model.bin``/``.h5``/``.msgpack`` variants are skipped) and appends an entry to
``weights/manifest.json`` with size, per-file SHA-256 and licence.

The pipeline loads from these local directories, never from the network at run time
(``HF_HUB_OFFLINE=1`` is set by ``obj3d.inference`` when a local directory is used).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = REPO_ROOT / "weights"

# key -> (repo id, licence, role)
MODELS: dict[str, dict[str, str]] = {
    "grounding-dino-tiny": {
        "repo_id": "IDEA-Research/grounding-dino-tiny",
        "licence": "Apache-2.0",
        "role": "open-vocabulary detection (detect stage)",
    },
    "sam2.1-hiera-small": {
        "repo_id": "facebook/sam2.1-hiera-small",
        "licence": "Apache-2.0",
        "role": "prompted segmentation (segment stage)",
    },
    "dinov2-small": {
        "repo_id": "facebook/dinov2-small",
        "licence": "Apache-2.0",
        "role": "crop appearance embeddings (identity stage)",
    },
}

ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "*.md"]
IGNORE = ["*.bin", "*.h5", "*.msgpack", "*.onnx", "*.pth", "*.pt"]


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def load_manifest() -> dict:
    path = WEIGHTS / "manifest.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema_version": 1, "models": {}}


def fetch(key: str, spec: dict[str, str]) -> dict:
    from huggingface_hub import snapshot_download

    dest = WEIGHTS / key
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[{key}] downloading {spec['repo_id']} ...")
    snapshot_download(
        repo_id=spec["repo_id"],
        local_dir=str(dest),
        allow_patterns=ALLOW,
        ignore_patterns=IGNORE,
    )
    files = []
    for path in sorted(dest.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        entry = {"path": path.relative_to(dest).as_posix(), "bytes": path.stat().st_size}
        if path.suffix == ".safetensors":
            entry["sha256"] = sha256_file(path)
        files.append(entry)
    entry = {
        "key": key,
        "repo_id": spec["repo_id"],
        "licence": spec["licence"],
        "role": spec["role"],
        "path": f"weights/{key}",
        "bytes": dir_size(dest),
        "files": files,
    }
    print(f"[{key}] {entry['bytes'] / 1048576:.1f} MB, {len(files)} files")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="only print what would be fetched")
    parser.add_argument("--only", nargs="*", choices=sorted(MODELS), help="subset of models")
    args = parser.parse_args()

    if args.list:
        for key, spec in MODELS.items():
            print(f"{key:22s} {spec['repo_id']:38s} {spec['licence']}")
        return

    manifest = load_manifest()
    keys = args.only or list(MODELS)
    total = 0
    for key in keys:
        entry = fetch(key, MODELS[key])
        manifest["models"][key] = entry
        total += entry["bytes"]
    manifest["total_bytes"] = sum(m["bytes"] for m in manifest["models"].values())
    (WEIGHTS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\ntotal: {total / 1048576:.1f} MB — manifest: {WEIGHTS / 'manifest.json'}")


if __name__ == "__main__":
    main()
