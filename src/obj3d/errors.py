"""Error hierarchy and process exit codes.

Exit codes are part of the CLI contract (ARCHITECTURE.md §6):

    0  ok
    2  usage / configuration error
    3  stage failed (or not implemented in this build)
    4  environment problem (missing binary, weights, CUDA)
    5  needs user confirmation (ambiguous identity, no target found)
"""

from __future__ import annotations

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_STAGE = 3
EXIT_ENV = 4
EXIT_CONFIRM = 5


class Obj3dError(Exception):
    """Base class. ``exit_code`` drives the CLI return value."""

    exit_code: int = EXIT_STAGE

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message if not self.detail else f"{self.message} ({self.detail})"


class ConfigError(Obj3dError):
    """Bad YAML, unknown section, invalid value, missing required key."""

    exit_code = EXIT_USAGE


class UsageError(Obj3dError):
    """Wrong CLI arguments / mutually exclusive options."""

    exit_code = EXIT_USAGE


class StageError(Obj3dError):
    """A stage ran and failed. Never swallowed."""

    exit_code = EXIT_STAGE


class StageNotImplemented(StageError):
    """A stage that exists in the contract but not in this build.

    Deliberately *not* a silent success: the CLI exits 3 and says so.
    """

    exit_code = EXIT_STAGE


class EnvironmentProblem(Obj3dError):
    """Missing COLMAP, missing weights, no CUDA device, unwritable output."""

    exit_code = EXIT_ENV


class NeedsConfirmation(Obj3dError):
    """Ambiguous target/identity: the run must stop and ask a human."""

    exit_code = EXIT_CONFIRM
