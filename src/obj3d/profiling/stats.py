"""``stats.json`` payload and writer (ARCHITECTURE.md §8.2)."""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from ..io.atomic import atomic_write_json
from .meter import Meter

SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_stats(
    *,
    stage: str,
    status: str,
    meter: Meter | None,
    counters: Mapping[str, Any] | None = None,
    views_used: list[str] | None = None,
    views_excluded: list[str] | None = None,
    run_id: str | None = None,
    cache_key: str | None = None,
    config_hash: str | None = None,
    skipped: bool = False,
    versions: Mapping[str, str] | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "run_id": run_id,
        "status": status,
        "started_at": getattr(meter, "started_at_iso", None) or utc_now(),
        "finished_at": utc_now(),
    }
    if meter is not None:
        payload.update(meter.as_dict())
    else:
        payload.update(
            {
                "runtime_s": 0.0,
                "peak_rss_mb": None,
                "peak_vram_mb": None,
                "peak_cpu_pct": None,
                "peak_gpu_util_pct": None,
                "gpu": {"name": None, "sampler": "none", "interval_s": None, "samples": 0},
            }
        )
    payload["counters"] = dict(counters or {})
    payload["views_used"] = sorted(views_used or [])
    payload["views_excluded"] = sorted(views_excluded or [])
    payload["cache_key"] = cache_key
    payload["skipped"] = skipped
    payload["config_hash"] = config_hash
    payload["versions"] = dict(versions or default_versions())
    payload["errors"] = list(errors or [])
    return payload


def default_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform(terse=True)}
    try:
        import obj3d

        versions["obj3d"] = getattr(obj3d, "__version__", "unknown")
    except Exception:  # pragma: no cover
        pass
    for name in ("numpy", "trimesh", "torch", "cv2"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            continue
    return versions


def write_stats(path: Path, payload: Mapping[str, Any]) -> Path:
    return atomic_write_json(Path(path), dict(payload))
