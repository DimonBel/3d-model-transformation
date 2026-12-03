"""Seed selection: which candidate instance is *the* object? (never guess, ARCHITECTURE §2 row 2).

Rules:
  * an explicit ``--select`` box is a confirmation by construction;
  * otherwise the highest-scoring candidate is the provisional seed;
  * if the seed image contains a second, well-separated candidate within ``ambiguous_margin`` of
    the best score, the run is **ambiguous**: write ``requires_confirmation: true`` and stop with
    exit 5 unless the user confirms (``--yes`` or an explicit ``--select``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..io.atomic import read_json
from .boxes import box_iou

SCHEMA_VERSION = 1


@dataclass(slots=True)
class Candidate:
    view_id: int
    image_name: str
    image_width: int
    image_height: int
    box: list[float]
    score: float
    label: str
    source: str = "grounding_dino"
    index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "image_name": self.image_name,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "box": [round(float(v), 3) for v in self.box],
            "score": round(float(self.score), 4),
            "label": self.label,
            "source": self.source,
            "candidate_index": self.index,
        }


@dataclass(slots=True)
class SeedDecision:
    image_name: str
    box: list[float]
    score: float
    view_id: int
    requires_confirmation: bool = False
    ambiguous: list[dict[str, Any]] = field(default_factory=list)
    method: str = "auto_top_score"

    def to_selection(self, *, prompt: str | None, category: str | None, model: dict[str, Any], confirmed: bool) -> dict[str, Any]:
        from ..profiling.stats import utc_now

        return {
            "schema_version": SCHEMA_VERSION,
            "prompt": prompt,
            "category": category,
            "seed": {
                "view_id": self.view_id,
                "image_name": self.image_name,
                "box": [round(float(v), 3) for v in self.box],
                "score": round(float(self.score), 4),
            },
            "confirmed": bool(confirmed),
            "requires_confirmation": bool(self.requires_confirmation and not confirmed),
            "confirmation": {
                "method": self.method,
                "by": "cli" if confirmed else None,
                "at": utc_now() if confirmed else None,
            },
            "ambiguous": self.ambiguous,
            "model": model,
        }


def choose_seed(
    candidates_by_view: list[dict[str, Any]],
    *,
    ambiguous_margin: float = 0.08,
    separation_iou: float = 0.5,
) -> SeedDecision | None:
    """Pick the seed from ``[{view_id, image_name, boxes:[candidate...]}]`` (original pixels)."""
    best: tuple[float, int, dict] | None = None
    for view in candidates_by_view:
        for candidate in view.get("candidates", []):
            score = float(candidate.get("score", 0.0))
            if best is None or score > best[0]:
                best = (score, int(view["view_id"]), {**candidate, "view_id": view["view_id"], "image_name": view["image_name"]})
    if best is None:
        return None

    score, view_id, seed = best
    ambiguous: list[dict[str, Any]] = []
    for view in candidates_by_view:
        if int(view["view_id"]) != view_id:
            continue
        for other in view.get("candidates", []):
            if other is seed:
                continue
            other_score = float(other.get("score", 0.0))
            if other_score >= score - ambiguous_margin and box_iou(other["box"], seed["box"]) < separation_iou:
                ambiguous.append(
                    {
                        "candidate_index": other.get("candidate_index"),
                        "box": [round(float(v), 3) for v in other["box"]],
                        "score": round(other_score, 4),
                        "label": other.get("label"),
                    }
                )
    return SeedDecision(
        image_name=str(seed["image_name"]),
        box=[float(v) for v in seed["box"]],
        score=float(score),
        view_id=view_id,
        requires_confirmation=bool(ambiguous),
        ambiguous=ambiguous,
    )


def load_selection(path) -> dict[str, Any]:
    return read_json(path)
