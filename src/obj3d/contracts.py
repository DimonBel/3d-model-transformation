"""Stage identities and the result object every stage returns.

Stage ids are user-visible: they name CLI commands, config sections, cache keys and
``output/<stage>/stats.json``. Keep them in sync with ARCHITECTURE.md §2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# Ordered pipeline. ``identity_recheck`` is a first-class stage (ADR-002/F6) even though it
# re-runs ``segment`` for changed views.
STAGES: tuple[str, ...] = (
    "ingest",
    "detect",
    "identity",
    "segment",
    "preprocess",
    "cameras",
    "identity_recheck",
    "reconstruct",
    "isolate",
    "export",
)

# Stage id -> config section. ``identity`` and ``identity_recheck`` share one section,
# ``reconstruct`` maps to ``reconstruction`` (the section name predates the stage id).
CONFIG_SECTION: dict[str, str] = {
    "ingest": "ingest",
    "detect": "detect",
    "identity": "identity",
    "segment": "segment",
    "preprocess": "preprocess",
    "cameras": "cameras",
    "identity_recheck": "identity",
    "reconstruct": "reconstruction",
    "isolate": "isolate",
    "export": "export",
}

# Stages that must never see a held-out view (review F2 / PROTOCOL §3.2).
HONOURING_STAGES: tuple[str, ...] = ("segment", "preprocess", "reconstruct", "isolate", "export")

# Stages implemented in this build. Everything else exits 3 with an explicit message.
IMPLEMENTED_STAGES: tuple[str, ...] = (
    "ingest",
    "detect",
    "identity",
    "segment",
    "preprocess",
    "cameras",
    "identity_recheck",
    "reconstruct",
    "isolate",
    "export",
)

StageStatus = Literal["ok", "skipped", "failed", "needs_confirmation"]


@dataclass(slots=True)
class StageResult:
    """What ``run(cfg, ctx)`` returns. Serialised into ``output/<stage>/stats.json``."""

    stage: str
    status: StageStatus
    outputs: list[Path] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    error: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "skipped")


def unimplemented_message(stage: str) -> str:
    """The exact text used for every not-implemented stage (tests assert it)."""
    return (
        f"stage '{stage}' is not implemented in this build "
        f"(implemented: {', '.join(IMPLEMENTED_STAGES)}); "
        "see docs/ARCHITECTURE.md §2 for the stage contracts"
    )
