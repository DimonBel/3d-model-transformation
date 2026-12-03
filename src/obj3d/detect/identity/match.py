"""Identity decision logic — pure functions, no models (unit-testable offline).

The one thing this must never do is accept a *category* match: appearance similarity alone is
explicitly insufficient. Acceptance requires appearance **and** local geometric verification.
Pre-SfM there is no track evidence, and the code says so (``tracks: None``) instead of inventing it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ACCEPTED = "accepted"
REJECTED = "rejected"
AMBIGUOUS = "ambiguous"


@dataclass(slots=True)
class Decision:
    decision: str
    reason: str | None
    score: float
    evidence: dict[str, Any] = field(default_factory=dict)


def combined_score(appearance: float, local_inliers: int, *, min_inliers: int, appearance_weight: float) -> float:
    local = min(1.0, local_inliers / max(1, 2 * min_inliers))
    weight = max(0.0, min(1.0, appearance_weight))
    return round(weight * appearance + (1.0 - weight) * local, 4)


def area_prior(seed_area: float, candidate_area: float) -> float:
    """Plausibility of a candidate being the same object seen closer/farther.

    Ratio of areas, clamped to [0,1] at a factor of 8 either way. Used as a tie-break and as
    evidence only — never as an accept/reject gate (perspective can be extreme).
    """
    if seed_area <= 0 or candidate_area <= 0:
        return 0.0
    ratio = max(candidate_area / seed_area, seed_area / candidate_area)
    if ratio <= 1.0:
        return 1.0
    return float(max(0.0, 1.0 - (ratio - 1.0) / 7.0))


def decide(
    *,
    appearance: float,
    local_inliers: int,
    min_similarity: float,
    min_inliers: int,
    appearance_weight: float = 0.6,
    seed_area: float = 0.0,
    candidate_area: float = 0.0,
    local_matches: int = 0,
    extra: dict[str, Any] | None = None,
) -> Decision:
    evidence: dict[str, Any] = {
        "appearance": round(float(appearance), 4),
        "local_inliers": int(local_inliers),
        "local_matches": int(local_matches),
        "area_prior": round(area_prior(seed_area, candidate_area), 4) if seed_area else None,
        # Pre-SfM identity: track evidence does not exist yet. 1c's identity_recheck fills it.
        "tracks": None,
    }
    if extra:
        evidence.update(extra)
    score = combined_score(appearance, local_inliers, min_inliers=min_inliers, appearance_weight=appearance_weight)

    if appearance < min_similarity:
        return Decision(
            decision=REJECTED,
            reason="appearance_below_threshold",
            score=score,
            evidence=evidence,
        )
    if local_inliers < min_inliers:
        # Looks like the same category, but the geometry was not verified: a human decides.
        return Decision(
            decision=AMBIGUOUS,
            reason="weak_local_verification",
            score=score,
            evidence=evidence,
        )
    return Decision(decision=ACCEPTED, reason=None, score=score, evidence=evidence)
