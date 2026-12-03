"""Final-artefact contract checks that need no third-party library (PROTOCOL.md §8 G5/G5b).

Two independent things are checked:

- **completeness** — the frozen final-artefact contract (`docs/ARCHITECTURE.md` §2.2)
  requires six files plus at least one texture. `snapshot.REQUIRED`/`REQUIRED_PATTERNS` own the list;
  this module reports what is missing from a *snapshot*.
- **metadata coherence** — `metadata.json` must not claim something the artefact does not
  satisfy: a Y-up claim with `up.applied: false`, and a mask-vote-only isolation run
  (`isolation.visibility: "none"`), which the design declares must fail rather than degrade.

These are *flags for the report*: the harness records them as a gate failure with the exact
evidence rather than editing the architecture.
"""

from __future__ import annotations

import json
from pathlib import Path

#: Values that are a positive up-axis claim.
Y_CLAIMS = {"y", "+y", "up", "+up"}


def check_final_contract(root: Path, missing_required: list[str] | None = None) -> dict:
    """`root` is a snapshot directory (or the flat output tree)."""
    root = Path(root)
    problems: list[str] = []
    flags: list[str] = []

    missing = list(missing_required or [])
    for rel in missing:
        problems.append(f"missing required artefact: {rel}")

    metadata_path = root / "final" / "metadata.json"
    meta: dict | None = None
    if metadata_path.is_file():
        try:
            loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
            meta = loaded if isinstance(loaded, dict) else None
            if meta is None:
                problems.append("final/metadata.json is not a JSON object")
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"final/metadata.json unreadable: {exc}")

    up_claim = None
    up_applied = None
    visibility = None
    if meta is not None:
        units = meta.get("units") if isinstance(meta.get("units"), dict) else {}
        up_block = meta.get("up") if isinstance(meta.get("up"), dict) else {}
        up_claim = units.get("output_up_axis")
        up_applied = up_block.get("applied")
        isolation = meta.get("isolation") if isinstance(meta.get("isolation"), dict) else {}
        visibility = isolation.get("visibility")
        if isinstance(visibility, dict):  # tolerate {"source": "..."} form
            visibility = visibility.get("source")

        # R6: do not claim Y-up unless the rotation was actually applied.
        claim_is_y = str(up_claim).strip().lower() in Y_CLAIMS
        if claim_is_y and up_applied is not True:
            problems.append(
                f"metadata claims output_up_axis={up_claim!r} while up.applied={up_applied!r} "
                f"the artefact is not Y-up, so the claim is false")
        if up_applied is True and not claim_is_y:
            problems.append(
                f"metadata says up.applied=true but units.output_up_axis={up_claim!r}")

        # Mask-vote-only isolation must not pass silently.
        if str(visibility).strip().lower() in {"none", "mask_vote", "mask_vote_only"}:
            problems.append(
                f"metadata isolation.visibility={visibility!r} means mask-vote-only, which F4 "
                f"is forbidden as a success")
        if isolation.get("mask_vote_only") is True and str(visibility).lower() != "none":
            flags.append("isolation.mask_vote_only=true reported alongside a visibility source")

    return {
        "ok": not problems,
        "problems": problems,
        "flags": flags,
        "metadata_present": meta is not None,
        "units_output_up_axis": up_claim,
        "up_applied": up_applied,
        "isolation_visibility": visibility,
        "missing": missing,
    }
