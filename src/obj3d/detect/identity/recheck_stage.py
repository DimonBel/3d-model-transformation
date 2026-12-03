"""CLI stage for the post-SfM identity recheck (ADR-002, F6).

Reads the pre-SfM decisions plus the COLMAP sparse model, rewrites ``detections/identity.json``
with geometric evidence, and records ``detections/identity_recheck.json``. It never runs SfM and
never edits masks — the partial ``segment --changed-only`` wave does that next (see
``obj3d.preprocess.reconcile`` for the view-set update that follows).
"""

from __future__ import annotations

from ...contracts import StageResult
from ...errors import StageError
from ...io.atomic import atomic_write_json, read_json
from ...profiling.meter import Meter
from ...profiling.stats import build_stats, write_stats
from .recheck import (
    accepted_names,
    changed_views,
    load_reconstruction,
    recheck,
)

STAGE = "identity_recheck"


def run(cfg, ctx, *, force: bool = False) -> StageResult:
    section = dict(ctx.section("identity"))
    recheck_cfg = dict(section.get("recheck") or {})
    if not bool(recheck_cfg.get("enabled", True)):
        ctx.logger.info(STAGE, "disabled", "identity.recheck.enabled=false; identity.json unchanged")
        return StageResult(stage=STAGE, status="skipped", message="identity.recheck.enabled=false")

    index = ctx.load_index()
    identity_path = ctx.out("detections", "identity.json")
    candidates_path = ctx.out("detections", "candidates.json")
    if not identity_path.is_file():
        raise StageError(f"identity.json missing at {identity_path}; run `obj3d identity` first")
    if not candidates_path.is_file():
        raise StageError(f"candidates.json missing at {candidates_path}; run `obj3d detect` first")
    identity = read_json(identity_path)
    candidates = read_json(candidates_path)

    sparse_dir = ctx.out("cameras", "sparse", "0")
    if not (sparse_dir / "images.bin").is_file() and not (sparse_dir / "images.txt").is_file():
        raise StageError(
            f"sparse model missing at {sparse_dir}; run `obj3d cameras` before identity_recheck"
        )
    reconstruction = load_reconstruction(sparse_dir)

    min_track_overlap = int(recheck_cfg.get("min_track_overlap", 3))
    min_box_agreement = float(recheck_cfg.get("min_box_agreement", 0.5))
    propagate = bool(recheck_cfg.get("propagate", True))
    max_rounds = int(recheck_cfg.get("max_rounds", 6))

    with Meter() as meter:
        payload = recheck(
            identity=identity,
            candidates=candidates,
            reconstruction=reconstruction,
            min_track_overlap=min_track_overlap,
            min_box_agreement=min_box_agreement,
            propagate=propagate,
            max_rounds=max_rounds,
        )
    changed = changed_views(identity, payload)
    accepted = accepted_names(payload)

    atomic_write_json(identity_path, payload)
    evidence_path = atomic_write_json(
        ctx.out("detections", "identity_recheck.json"),
        {
            "schema_version": 1,
            "at": payload["recheck"]["at"],
            "seed": payload["recheck"]["seed"],
            "params": {
                "min_track_overlap": min_track_overlap,
                "min_box_agreement": min_box_agreement,
                "propagate": propagate,
                "max_rounds": max_rounds,
                "forced": bool(force),
            },
            "counts": payload["counts"],
            "changed": changed,
            "seed_object_points": payload["recheck"]["seed_object_points"],
            "accepted_object_points": payload["recheck"].get("accepted_object_points"),
            "rounds_run": payload["recheck"].get("rounds_run"),
            "views": [
                {
                    "view_id": row.get("view_id"),
                    "image_name": row["image_name"],
                    "decision": row.get("decision"),
                    "decision_pre_sfm": row.get("decision_pre_sfm"),
                    "reason": row.get("reason"),
                    "evidence": row.get("recheck") or {},
                    "box": row.get("box"),
                }
                for row in payload["views"]
            ],
        },
    )

    viewset_path = ctx.out("datasets", "viewset.json")
    excluded = [
        row["image_name"] for row in read_json(viewset_path)["views"] if row.get("excluded")
    ] if viewset_path.is_file() else []

    stats = build_stats(
        stage=STAGE,
        status="ok",
        meter=meter,
        counters={
            **payload["counts"],
            "changed": len(changed),
            "seed_object_points": payload["recheck"]["seed_object_points"],
            "min_track_overlap": min_track_overlap,
            "min_box_agreement": min_box_agreement,
            "propagate": propagate,
            "max_rounds": max_rounds,
            "rounds_run": payload["recheck"].get("rounds_run"),
            "accepted_object_points": payload["recheck"].get("accepted_object_points"),
            "newly_accepted_by_propagation": payload["recheck"].get("newly_accepted_by_propagation"),
            "forced": bool(force),
            "sparse_model_dir": str(sparse_dir),
        },
        views_used=accepted,
        views_excluded=excluded,
        run_id=ctx.run_id,
        config_hash=ctx.config_hash,
    )
    write_stats(ctx.out("detections", "stats_identity_recheck.json"), stats)
    ctx.write_run_manifest(
        {"identity_recheck": {"views_used": accepted, "views_excluded": excluded}}, index=index
    )
    for name in changed:
        row = next(r for r in payload["views"] if r["image_name"] == name)
        ctx.logger.info(
            STAGE,
            "changed",
            f"{row.get('decision_pre_sfm')} -> {row.get('decision')}",
            image=name,
            track_overlap=(row.get("recheck") or {}).get("track_overlap"),
            projected_ratio=(row.get("recheck") or {}).get("projected_ratio"),
        )
    ctx.logger.info(
        STAGE,
        "done",
        f"{payload['counts']['accepted']} accepted ({payload['counts']['newly_accepted']} new), "
        f"{payload['counts']['rejected']} rejected, {payload['counts']['ambiguous']} ambiguous",
    )
    return StageResult(
        stage=STAGE,
        status="ok",
        outputs=[identity_path, evidence_path, ctx.out("detections", "stats_identity_recheck.json")],
        stats=stats,
        message=(
            f"{payload['counts']['newly_accepted']} newly accepted, "
            f"{payload['counts']['rejected']} rejected, {payload['counts']['ambiguous']} ambiguous"
        ),
    )
