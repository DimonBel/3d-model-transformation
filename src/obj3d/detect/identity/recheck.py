"""Stage 3b — identity recheck after SfM (ADR-002, review F6).

The pre-SfM pass compares *appearance*; two identical statues pass that test. The only signal that
separates them is geometry: do the candidate's 2D observations belong to the same **3D tracks** as
the confirmed seed object? This stage answers that with COLMAP's sparse model and rewrites
``identity.json``. It never accepts on appearance alone, and it never touches SfM.

Evidence per candidate (all recorded in ``identity_recheck.json``):

* ``track_overlap`` — number of the seed's in-box 3D points that this view also observes **inside
  its candidate box** (i.e. the same physical structure, not merely the same scene);
* ``projected_ratio`` — fraction of those 3D points that the candidate's *camera* reprojects into
  the candidate box (independent of the observations, so a wrong box shows up);
* ``appearance`` / ``local_inliers`` — carried from the pre-SfM pass for audit only.

Decision: accept iff ``track_overlap >= min_track_overlap`` **and**
``projected_ratio >= min_box_agreement``; if the tracks agree but the box does not, the view is
``ambiguous`` (a human decides); otherwise it is rejected with a machine-readable reason.

Iteration 2 adds **track propagation**: after the seed round, a view that shares
``>= min_track_overlap`` tracks with the union of already-accepted views is the same physical
object (measured on a 360-degree orbit, where front views share no tracks with a back-facing
seed). Propagation never uses appearance, and pre-SfM acceptance is still re-evaluated against
the tracks, so the recheck can revoke a pre-SfM match (review F1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from ...errors import StageError
from ...io.atomic import atomic_write_json, read_json
from ...io.index import Index
from ...profiling.stats import utc_now

ACCEPTED = "accepted"
REJECTED = "rejected"
AMBIGUOUS = "ambiguous"
USABLE_MASK_STATES = {"clean", "partial", "occluded"}


@dataclass(slots=True)
class Evaluation:
    decision: str
    reason: str | None
    track_overlap: int
    projected_ratio: float
    shared_total: int
    evidence: dict[str, Any] = field(default_factory=dict)


def box_contains(box: Iterable[float], uv: np.ndarray) -> bool:
    x0, y0, x1, y1 = [float(v) for v in box]
    return bool(x0 <= uv[0] <= x1 and y0 <= uv[1] <= y1)


def project(points: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world points to pixels; returns ``(uv, depth)``."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cam = points @ np.asarray(R, dtype=np.float64).T + np.asarray(t, dtype=np.float64)
    depth = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * cam[:, 0] / depth + K[0, 2]
        v = K[1, 1] * cam[:, 1] / depth + K[1, 2]
    return np.stack([u, v], axis=1), depth


def evaluate_candidate(
    *,
    object_points: Mapping[int, np.ndarray],
    view_observations: Mapping[int, np.ndarray],
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    box: Iterable[float],
    min_track_overlap: int,
    min_box_agreement: float,
) -> Evaluation:
    """Pure geometry: shared tracks inside the box + reprojection agreement."""
    ids = [pid for pid in object_points if pid in view_observations]
    shared_total = len(ids)
    overlap = sum(1 for pid in ids if box_contains(box, view_observations[pid]))

    xyz = np.asarray([object_points[pid] for pid in object_points], dtype=np.float64)
    ratio = 0.0
    if len(xyz):
        uv, depth = project(xyz, R, t, K)
        valid = depth > 1e-9
        if valid.any():
            inside = np.array([box_contains(box, uv[i]) for i in np.nonzero(valid)[0]])
            ratio = float(inside.sum()) / float(len(xyz))

    evidence = {
        "track_overlap": int(overlap),
        "projected_ratio": round(ratio, 4),
        "shared_tracks_total": int(shared_total),
        "min_track_overlap": int(min_track_overlap),
        "min_box_agreement": float(min_box_agreement),
    }
    if overlap >= min_track_overlap:
        if ratio >= min_box_agreement:
            return Evaluation(ACCEPTED, None, overlap, ratio, shared_total, evidence)
        return Evaluation(
            AMBIGUOUS, "tracks_overlap_but_projection_disagrees", overlap, ratio, shared_total, evidence
        )
    reason = "no_shared_tracks" if overlap == 0 else f"track_overlap<{min_track_overlap}"
    return Evaluation(REJECTED, reason, overlap, ratio, shared_total, evidence)


# -- COLMAP adapter ---------------------------------------------------------------------------


def _rigid_of(image) -> tuple[np.ndarray, np.ndarray]:
    rigid = image.cam_from_world
    if callable(rigid):
        rigid = rigid()
    return np.asarray(rigid.rotation.matrix(), dtype=np.float64), np.asarray(rigid.translation, dtype=np.float64)


def _observations_of(image) -> dict[int, np.ndarray]:
    observations: dict[int, np.ndarray] = {}
    for point2d in image.points2D:
        if not point2d.has_point3D():
            continue
        observations[int(point2d.point3D_id)] = np.asarray(point2d.xy, dtype=np.float64)
    return observations


def seed_object_points(reconstruction, seed_image, seed_box: Iterable[float]) -> dict[int, np.ndarray]:
    """3D points the seed image observes **inside its confirmed box** (the object's structure)."""
    observations = _observations_of(seed_image)
    points: dict[int, np.ndarray] = {}
    for point_id, uv in observations.items():
        if not box_contains(seed_box, uv):
            continue
        if point_id not in reconstruction.points3D:  # pycolmap's Point3DMap has no .get()
            continue
        point = reconstruction.points3D[point_id]
        points[point_id] = np.asarray(point.xyz, dtype=np.float64)
    return points


def load_reconstruction(sparse_dir: Path):
    try:
        import pycolmap  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - dependency tier
        raise StageError("pycolmap is required for identity_recheck (`pip install .[sfm]`)") from exc
    try:
        return pycolmap.Reconstruction(str(sparse_dir))
    except Exception as exc:
        raise StageError(f"cannot read sparse model at {sparse_dir}: {exc}") from exc


def recheck(
    *,
    identity: dict[str, Any],
    candidates: dict[str, Any],
    reconstruction,
    min_track_overlap: int = 3,
    min_box_agreement: float = 0.5,
    propagate: bool = True,
    max_rounds: int = 6,
) -> dict[str, Any]:
    """Re-evaluate every non-seed candidate against the object's 3D tracks.

    ``identity`` and ``candidates`` are the JSON payloads of the pre-SfM stages; the return value is
    the rewritten ``identity`` payload (the caller writes it).

    Every non-seed view is re-decided, including views accepted before SfM: this is what lets the
    recheck revoke a same-category instance that appearance matched (review F1). Identity then
    propagates **transitively over shared tracks**: a view that shares ``>= min_track_overlap``
    tracks with the seed *or with any already-accepted view* is the same physical object. Without
    propagation a 360-degree orbit fails, because the seed's back-facing points are not observable
    from the front, so front views have zero overlap with the seed even though they share hundreds
    of tracks with the accepted side views (measured on a 66-view orbit). The union of accepted
    views' in-box points is the object's evolving structure; appearance is never a decision input.
    """
    seed = identity.get("seed") or {}
    seed_name = seed.get("image_name")
    seed_box = seed.get("box")
    if not seed_name or not seed_box:
        raise StageError("identity.json has no seed; run `obj3d detect` first")
    seed_image = reconstruction.find_image_with_name(str(seed_name))
    if seed_image is None:
        raise StageError(
            f"seed view {seed_name!r} is not registered in the sparse model; cannot recheck identity"
        )
    object_points = seed_object_points(reconstruction, seed_image, seed_box)
    if not object_points:
        raise StageError(
            "the seed box contains no 3D points: nothing to match against "
            "(check that the seed box is on the object and that SfM registered that view)"
        )

    candidates_by_name = {row["image_name"]: row for row in candidates.get("views", [])}
    contexts: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    decisions: dict[str, dict[str, Any]] = {}

    for row in identity.get("views", []):
        name = row["image_name"]
        order.append(name)
        previous = row.get("decision")
        decision: dict[str, Any] = {
            "pre_sfm": previous,
            "decision": previous,
            "reason": row.get("reason") if previous != ACCEPTED else None,
            "round": 0,
            "accepted_via": "pre_sfm" if previous == ACCEPTED else None,
            "skipped": None,
        }
        if name == seed_name:
            # The seed defines the reference tracks; it is never re-decided against itself.
            decision["skipped"] = "seed view"
            decisions[name] = decision
            continue
        candidate_rows = candidates_by_name.get(name, {}).get("candidates", [])
        box = row.get("box")
        if not box and candidate_rows:
            box = candidate_rows[0].get("box")
        if not box:
            decision["skipped"] = "no candidate box"
            decisions[name] = decision
            continue
        image = reconstruction.find_image_with_name(name)
        if image is None:
            decision.update(decision=REJECTED, reason="unregistered", round=0)
            decision["recheck"] = {
                "track_overlap": 0,
                "projected_ratio": 0.0,
                "shared_tracks_total": 0,
            }
            decisions[name] = decision
            continue
        camera = reconstruction.cameras[image.camera_id]
        observations = _observations_of(image)
        rigid = _rigid_of(image)
        contexts[name] = {
            "row": row,
            "box": box,
            "observations": observations,
            "K": np.asarray(camera.calibration_matrix(), dtype=np.float64),
            "R": rigid[0],
            "t": rigid[1],
            "in_box_points": {
                pid: np.asarray(reconstruction.points3D[pid].xyz, dtype=np.float64)
                for pid, uv in observations.items()
                if box_contains(box, uv) and pid in reconstruction.points3D
            },
        }
        decisions[name] = decision

    def _evaluate(context: dict[str, Any], points: Mapping[int, np.ndarray]) -> Evaluation:
        return evaluate_candidate(
            object_points=points,
            view_observations=context["observations"],
            R=context["R"],
            t=context["t"],
            K=context["K"],
            box=context["box"],
            min_track_overlap=min_track_overlap,
            min_box_agreement=min_box_agreement,
        )

    def _decide(
        overlap: int, seed_ratio: float, *, allow_override: bool = True
    ) -> tuple[str, str | None, str]:
        """Track overlap against the growing object; box agreement against the seed's structure.

        The seed's points are a stable, one-view structure, so their reprojection ratio stays a
        meaningful "is the box on the object" test even when the accepted union spans all sides.
        The union-wide ratio is recorded for audit but would shrink with every new side accepted.
        An overwhelming overlap (>= 10x the minimum, at least 30 tracks) is accepted with an
        explicit ``overlap_override`` gate: a cropped detector box can push the seed's far-side
        points outside the 2D box, but 30+ shared 3D tracks inside the box are not a coincidence.
        """
        if overlap < min_track_overlap:
            reason = "no_shared_tracks" if overlap == 0 else f"track_overlap<{min_track_overlap}"
            return REJECTED, reason, "none"
        if seed_ratio >= min_box_agreement:
            return ACCEPTED, None, "seed_projection"
        if allow_override and overlap >= max(10 * int(min_track_overlap), 30):
            return ACCEPTED, None, "overlap_override"
        return AMBIGUOUS, "tracks_overlap_but_projection_disagrees", "seed_projection"

    # round 0: every non-seed view against the seed's own structure (pre-SfM acceptance is not a
    # free pass: this is where a same-category instance is revoked)
    seed_evaluations: dict[str, Evaluation] = {}
    for name, context in contexts.items():
        decision = decisions[name]
        evaluation = _evaluate(context, object_points)
        seed_evaluations[name] = evaluation
        verdict, reason, gate = _decide(evaluation.track_overlap, evaluation.projected_ratio)
        if verdict != ACCEPTED:
            accepted_via = None
        elif decision["pre_sfm"] == ACCEPTED:
            accepted_via = "pre_sfm"
        elif gate == "overlap_override":
            accepted_via = "overlap_override"
        else:
            accepted_via = "seed"
        decision.update(
            decision=verdict,
            reason=reason,
            round=0,
            accepted_via=accepted_via,
            box_gate=gate,
            seed_track_overlap=evaluation.track_overlap,
            seed_projected_ratio=round(evaluation.projected_ratio, 4),
            recheck=evaluation.evidence,
        )

    # rounds 1..N: propagate over the union of accepted views' in-box points
    accepted_points: dict[int, np.ndarray] = dict(object_points)
    for name, decision in decisions.items():
        context = contexts.get(name)
        if context is not None and decision["decision"] == ACCEPTED:
            accepted_points.update(context["in_box_points"])

    rounds_run = 0
    propagation_accepts = 0
    if propagate:
        for round_index in range(1, int(max_rounds) + 1):
            progressed = False
            for name, context in contexts.items():
                decision = decisions[name]
                if decision["decision"] == ACCEPTED:
                    continue
                evaluation = _evaluate(context, accepted_points)
                seed_ratio = float(seed_evaluations[name].projected_ratio)
                verdict, reason, gate = _decide(evaluation.track_overlap, seed_ratio)
                decision["union_track_overlap"] = evaluation.track_overlap
                decision["union_projected_ratio"] = round(evaluation.projected_ratio, 4)
                decision["seed_projected_ratio"] = round(seed_ratio, 4)
                decision["box_gate"] = gate
                evidence = dict(evaluation.evidence)
                evidence["projected_ratio"] = round(seed_ratio, 4)
                evidence["union_projected_ratio"] = round(evaluation.projected_ratio, 4)
                evidence["box_gate"] = gate
                decision["recheck"] = evidence
                decision.update(decision=verdict, reason=reason, round=round_index)
                if verdict == ACCEPTED:
                    decision.update(accepted_via="propagation", reason=None)
                    accepted_points.update(context["in_box_points"])
                    propagation_accepts += 1
                    progressed = True
                else:
                    decision.update(accepted_via=None)
            rounds_run = round_index
            if not progressed:
                break

    # final evidence for views never accepted: union overlap + seed projection ratio
    for name, context in contexts.items():
        decision = decisions[name]
        if decision["decision"] == ACCEPTED:
            continue
        evaluation = _evaluate(context, accepted_points)
        seed_ratio = float(seed_evaluations[name].projected_ratio)
        verdict, reason, gate = _decide(evaluation.track_overlap, seed_ratio)
        evidence = dict(evaluation.evidence)
        evidence["projected_ratio"] = round(seed_ratio, 4)
        evidence["union_projected_ratio"] = round(evaluation.projected_ratio, 4)
        evidence["box_gate"] = gate
        decision.update(decision=verdict, reason=reason, recheck=evidence, box_gate=gate)
        if verdict != ACCEPTED:
            decision.update(accepted_via=None)

    rows: list[dict[str, Any]] = []
    for name in order:
        row = next(item for item in identity.get("views", []) if item["image_name"] == name)
        decision = decisions[name]
        context = contexts.get(name)
        new_row = dict(row)
        new_row["decision_pre_sfm"] = decision["pre_sfm"]
        new_row["recheck_round"] = int(decision.get("round") or 0)
        new_row["decision"] = decision["decision"]
        new_row["reason"] = decision["reason"]
        if decision.get("skipped"):
            new_row["recheck"] = {"skipped": decision["skipped"]}
            rows.append(new_row)
            continue
        if context is None:  # unregistered: keep the explicit rejection evidence
            new_row["recheck"] = decision.get(
                "recheck",
                {"track_overlap": 0, "projected_ratio": 0.0, "shared_tracks_total": 0},
            )
            rows.append(new_row)
            continue
        recheck_evidence = dict(decision.get("recheck") or {})
        if "seed_track_overlap" in decision:
            recheck_evidence["seed_track_overlap"] = int(decision["seed_track_overlap"])
            recheck_evidence["seed_projected_ratio"] = decision["seed_projected_ratio"]
        recheck_evidence["accepted_via"] = decision.get("accepted_via")
        recheck_evidence["propagation_round"] = int(decision.get("round") or 0)
        recheck_evidence["box_gate"] = decision.get("box_gate")
        evidence = dict(row.get("evidence") or {})
        evidence.update(recheck_evidence)
        evidence["tracks"] = recheck_evidence.get("track_overlap")
        overlap = int(recheck_evidence.get("track_overlap") or 0)
        ratio = float(recheck_evidence.get("projected_ratio") or 0.0)
        new_row.update(
            box=[round(float(v), 3) for v in context["box"]],
            evidence=evidence,
            recheck=recheck_evidence,
            score=round(
                min(1.0, overlap / max(1, 2 * min_track_overlap)) * 0.5 + ratio * 0.5,
                4,
            ),
        )
        rows.append(new_row)

    counts = {
        "views": len(rows),
        "accepted": sum(1 for r in rows if r.get("decision") == ACCEPTED),
        "rejected": sum(1 for r in rows if r.get("decision") == REJECTED),
        "ambiguous": sum(1 for r in rows if r.get("decision") == AMBIGUOUS),
        "newly_accepted": sum(
            1 for r in rows if r.get("decision") == ACCEPTED and r.get("decision_pre_sfm") != ACCEPTED
        ),
        "revoked": sum(
            1 for r in rows if r.get("decision") == REJECTED and r.get("decision_pre_sfm") == ACCEPTED
        ),
        "newly_rejected": sum(
            1 for r in rows if r.get("decision") == REJECTED and r.get("decision_pre_sfm") != REJECTED
        ),
    }
    payload = dict(identity)
    payload["views"] = rows
    payload["counts"] = counts
    payload["recheck"] = {
        "version": 2,
        "at": utc_now(),
        "seed": {"image_name": seed_name, "box": [round(float(v), 3) for v in seed_box]},
        "seed_object_points": len(object_points),
        "accepted_object_points": len(accepted_points),
        "min_track_overlap": int(min_track_overlap),
        "min_box_agreement": float(min_box_agreement),
        "propagate": bool(propagate),
        "max_rounds": int(max_rounds),
        "rounds_run": int(rounds_run),
        "newly_accepted_by_propagation": int(propagation_accepts),
        "method": (
            "shared COLMAP 3D tracks inside the candidate box + reprojection agreement; "
            "identity propagates transitively through accepted views (track-based, never appearance)"
        ),
    }
    return payload


def changed_views(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Views whose acceptance changed (drives the partial segment wave)."""
    old = {row["image_name"]: row.get("decision") for row in before.get("views", [])}
    changed = []
    for row in after.get("views", []):
        name = row["image_name"]
        if old.get(name) != row.get("decision"):
            changed.append(name)
    return changed


def accepted_names(identity: dict[str, Any]) -> list[str]:
    return [row["image_name"] for row in identity.get("views", []) if row.get("decision") == ACCEPTED]


def has_usable_mask(masks: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for row in masks.get("views", []):
        if row.get("mask_path") and row.get("mask_state") in USABLE_MASK_STATES:
            out.add(row["image_name"])
    return out


def read_json_or(path: Path, default: Any) -> Any:
    return read_json(path) if Path(path).is_file() else default


def index_order(index: Index) -> list[str]:
    return [view.image_name for view in index.views]
