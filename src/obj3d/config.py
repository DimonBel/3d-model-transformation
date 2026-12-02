"""Layered YAML configuration: defaults -> profile -> local overlay -> CLI overrides.

Rules (ARCHITECTURE.md §5.1):
  * ``configs/default.yaml`` is always loaded and holds every key.
  * profiles are deep-merged over it.
  * ``configs/local.yaml`` (gitignored) may override machine paths.
  * CLI flags win, and the resolved config is what ``config_hash`` hashes —
    except ``paths.*``, ``run.log_level`` and ``run.id`` which are excluded on purpose
    (they do not change stage outputs).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from .errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
PROFILE_DIR = REPO_ROOT / "configs" / "profiles"
LOCAL_CONFIG = REPO_ROOT / "configs" / "local.yaml"

# Keys excluded from the config hash (machine-local / cosmetic / per-run identity).
HASH_EXCLUDED: tuple[str, ...] = ("paths", "run.log_level", "run.id")

KNOWN_SECTIONS = (
    "run",
    "paths",
    "ingest",
    "detect",
    "identity",
    "segment",
    "preprocess",
    "cameras",
    "reconstruction",
    "isolate",
    "export",
    "cache",
)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; ``override`` wins, lists are replaced (not concatenated)."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - exercised via test with bad yaml
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def canonical_json(obj: Any) -> str:
    """Stable JSON for hashing: sorted keys, no whitespace, UTF-8 safe."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_keys(cfg: Mapping[str, Any], dotted: tuple[str, ...]) -> dict[str, Any]:
    """Return a deep copy without the given dotted keys (``a.b``)."""
    out = copy.deepcopy(dict(cfg))
    for path in dotted:
        parts = path.split(".")
        node: Any = out
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    return out


@dataclass(slots=True)
class Config:
    """Resolved configuration plus provenance."""

    data: dict[str, Any]
    sources: list[str]
    profile: str | None = None

    # ---- access -----------------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        value = self.data.get(name)
        if not isinstance(value, dict):
            raise ConfigError(f"config section '{name}' is missing or not a mapping")
        return value

    def require(self, dotted: str) -> Any:
        sentinel = object()
        value = self.get(dotted, sentinel)
        if value is sentinel:
            raise ConfigError(f"required config key missing: {dotted}")
        return value

    # ---- hashing ----------------------------------------------------------------
    @property
    def hash_input(self) -> dict[str, Any]:
        return _strip_keys(self.data, HASH_EXCLUDED)

    @property
    def hash(self) -> str:
        return "sha256:" + sha256_text(canonical_json(self.hash_input))

    def digest(self) -> str:
        """Short digest for filenames."""
        return self.hash.split(":", 1)[1][:16]

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)


def _validate(cfg: Mapping[str, Any]) -> None:
    unknown = sorted(set(cfg) - set(KNOWN_SECTIONS))
    if unknown:
        raise ConfigError(
            f"unknown config section(s): {', '.join(unknown)} "
            f"(known: {', '.join(KNOWN_SECTIONS)})"
        )
    run = cfg.get("run")
    if not isinstance(run, Mapping):  # pragma: no cover - default.yaml always provides it
        raise ConfigError("config section 'run' must be a mapping")
    target = run.get("target") or {}
    if not isinstance(target, Mapping):
        raise ConfigError("run.target must be a mapping")
    chosen = [k for k in ("prompt", "category", "selection") if target.get(k)]
    if len(chosen) > 1:
        raise ConfigError(
            "run.target selects more than one of prompt/category/selection: " + ", ".join(chosen)
        )
    exclude = run.get("exclude_views") or []
    if not isinstance(exclude, list) or not all(isinstance(v, str) for v in exclude):
        raise ConfigError("run.exclude_views must be a list of image names (strings)")
    threads = run.get("threads", 6)
    if not isinstance(threads, int) or threads < 1:
        raise ConfigError("run.threads must be a positive integer")


def load_config(
    config_path: Path | str | None = None,
    profile: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    local: Path | str | None = None,
    use_local: bool = True,
) -> Config:
    """Load and merge the configuration.

    ``overrides`` is a nested mapping (e.g. ``{"run": {"exclude_views": [...]}}``) applied last.
    """
    sources: list[str] = []
    base_path = Path(config_path) if config_path else DEFAULT_CONFIG
    data = _load_yaml(base_path)
    sources.append(str(base_path))

    if profile:
        prof_path = PROFILE_DIR / f"{profile}.yaml"
        if not prof_path.is_file():
            available = sorted(p.stem for p in PROFILE_DIR.glob("*.yaml"))
            raise ConfigError(
                f"unknown profile '{profile}' (available: {', '.join(available) or 'none'})"
            )
        data = deep_merge(data, _load_yaml(prof_path))
        sources.append(str(prof_path))

    local_path = Path(local) if local else LOCAL_CONFIG
    if use_local and local_path.is_file():
        data = deep_merge(data, _load_yaml(local_path))
        sources.append(str(local_path))

    if overrides:
        data = deep_merge(data, overrides)
        sources.append("<cli>")

    _validate(data)
    return Config(data=data, sources=sources, profile=profile)


def write_resolved(config: Config, path: Path) -> Path:
    """Write the resolved config next to a run (benchmark-comparable dump)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(config.as_dict(), sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    return path
