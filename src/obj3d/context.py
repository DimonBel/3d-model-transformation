"""``RunContext``: paths, logging, profiling and the GPU cleanup rule, for one invocation.

One context per CLI call. It owns:
  * the resolved config and its hash;
  * ``output/`` layout helpers;
  * the JSONL log file for this run;
  * the held-out view resolution (review F2) — a single place, so no stage re-invents it;
  * ``free_gpu()``, called between stages/models.
"""

from __future__ import annotations

import gc
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import Config
from .contracts import CONFIG_SECTION
from .io.atomic import atomic_write_json, ensure_dir
from .io.index import Index
from .profiling.stats import utc_now


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-") or "run"


@dataclass
class RunLogger:
    """JSONL log: one object per line, plus an optional human echo."""

    path: Path
    echo: bool = False

    def log(self, level: str, stage: str, event: str, msg: str = "", **fields: Any) -> None:
        record = {
            "ts": utc_now(),
            "level": level,
            "stage": stage,
            "event": event,
            "msg": msg,
        }
        extra = {k: v for k, v in fields.items() if v is not None}
        if extra:
            record["extra"] = extra
        ensure_dir(self.path.parent)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.echo:
            suffix = f" {json.dumps(extra, ensure_ascii=False)}" if extra else ""
            print(f"[{level}] {stage}:{event} {msg}{suffix}")

    def info(self, stage: str, event: str, msg: str = "", **fields: Any) -> None:
        self.log("INFO", stage, event, msg, **fields)

    def warning(self, stage: str, event: str, msg: str = "", **fields: Any) -> None:
        self.log("WARNING", stage, event, msg, **fields)

    def error(self, stage: str, event: str, msg: str = "", **fields: Any) -> None:
        self.log("ERROR", stage, event, msg, **fields)


@dataclass
class RunContext:
    config: Config
    output_root: Path
    logger: RunLogger
    data_dir: Path | None = None
    verbose: bool = False
    run_id: str | None = None
    exclude_views: list[str] = field(default_factory=list)
    views_file_sha256: str | None = None
    _stats_started: str = field(default_factory=utc_now)

    # ---- construction ---------------------------------------------------------------
    @classmethod
    def create(
        cls,
        config: Config,
        *,
        output_root: Path | str | None = None,
        data_dir: Path | str | None = None,
        verbose: bool = False,
        run_id: str | None = None,
        exclude_views: Iterable[str] = (),
        views_file_sha256: str | None = None,
    ) -> "RunContext":
        root = Path(output_root or config.get("paths.output", "output"))
        if not root.is_absolute():
            root = (Path.cwd() / root).resolve()
        ensure_dir(root)
        ensure_dir(root / "logs")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_path = root / "logs" / f"run-{stamp}-{os.getpid()}.jsonl"
        data = Path(data_dir) if data_dir else None
        if data is not None and not data.is_absolute():
            data = (Path.cwd() / data).resolve()
        return cls(
            config=config,
            output_root=root,
            logger=RunLogger(path=log_path, echo=verbose),
            data_dir=data,
            verbose=verbose,
            run_id=run_id or config.get("run.id"),
            exclude_views=sorted({str(v).strip() for v in exclude_views if str(v).strip()}),
            views_file_sha256=views_file_sha256,
        )

    # ---- paths ----------------------------------------------------------------------
    @property
    def stage_dir(self) -> Path:
        return self.output_root

    def out(self, *parts: str) -> Path:
        return self.output_root.joinpath(*parts)

    def ensure(self, *parts: str) -> Path:
        return ensure_dir(self.output_root.joinpath(*parts))

    @property
    def config_hash(self) -> str:
        return self.config.hash

    def section(self, stage: str) -> dict[str, Any]:
        return self.config.section(CONFIG_SECTION[stage])

    # ---- index / view sets ------------------------------------------------------------
    def load_index(self) -> Index:
        path = self.output_root / "datasets" / "index.json"
        if not path.is_file():
            from .errors import StageError

            raise StageError(f"index.json missing at {path}; run `obj3d ingest` first")
        return Index.load(path)

    def data_root(self) -> Path:
        """Where the source images live.

        ``--input/--data`` wins; otherwise the path recorded by ``ingest`` in
        ``datasets/manifest.json`` is used, so downstream stages do not need to repeat it.
        """
        if self.data_dir is not None:
            return Path(self.data_dir)
        manifest_path = self.output_root / "datasets" / "manifest.json"
        if manifest_path.is_file():
            from .io.atomic import read_json

            source = read_json(manifest_path).get("source_root")
            if source:
                return Path(source)
        from .errors import ConfigError

        raise ConfigError(
            "cannot locate the source images: pass --input/--data or run ingest first "
            "(datasets/manifest.json records source_root)"
        )

    def image_path(self, relative: str) -> Path:
        """Absolute path of a source image, using ``data_root()``."""
        return self.data_root() / Path(relative)

    def resolve_exclusions(self, index: Index) -> list[str]:
        """Validate ``run.exclude_views`` against the index and mark them (F2).

        Marking is in-memory (``View.excluded``); stages that write ``index.json`` persist it. The
        views stay ``active`` because the cameras stage must still register them.
        """
        unknown = sorted(set(self.exclude_views) - set(index.names()))
        if unknown:
            from .errors import ConfigError

            raise ConfigError(
                "run.exclude_views references images that are not in index.json: "
                + ", ".join(unknown[:5])
            )
        if self.exclude_views:
            index.mark_excluded(self.exclude_views)
        return list(self.exclude_views)

    def effective_names(self, index: Index) -> list[str]:
        return [v.image_name for v in index.effective(self.exclude_views)]

    # ---- version metadata -------------------------------------------------------------
    def versions(self) -> dict[str, str]:
        from .profiling.stats import default_versions

        return default_versions()

    def write_run_manifest(self, stages: dict[str, dict[str, Any]], index: Index | None = None) -> Path:
        """Effective per-view usage for the benchmark leak check (F2, §5.2 item 5)."""
        excluded = list(self.exclude_views)
        total = index.num_views if index is not None else None
        active = len(index.active()) if index is not None else None
        payload = {
            "schema_version": 1,
            "run_id": self.run_id,
            "config_hash": self.config_hash,
            "views": {"total": total, "active": active, "excluded": excluded},
            "stages": stages,
        }
        return atomic_write_json(self.output_root / "run_manifest.json", payload)

    # ---- lifecycle ---------------------------------------------------------------------
    def free_gpu(self) -> None:
        """Drop cached allocations and references between stages/models."""
        gc.collect()
        try:  # optional dependency
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():  # pragma: no cover - needs a GPU
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            return
