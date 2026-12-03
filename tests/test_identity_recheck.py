"""identity_recheck (shared 3D tracks), changed-only segment wave, and viewset reconcile (R2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from obj3d.detect.identity.recheck import (
    ACCEPTED,
    AMBIGUOUS,
    REJECTED,
    changed_views,
    evaluate_candidate,
    recheck,
)
from obj3d.errors import StageError

K = np.array([[50.0, 0.0, 50.0], [0.0, 50.0, 40.0], [0.0, 0.0, 1.0]])
BOX = [10.0, 10.0, 90.0, 70.0]


# -- pycolmap-shaped fakes -----------------------------------------------------------------------


class _Rigid:
    def __init__(self, R: np.ndarray, t: np.ndarray) -> None:
        self.rotation = _Rot(R)
        self.translation = np.asarray(t, dtype=np.float64)


class _Rot:
    def __init__(self, R: np.ndarray) -> None:
        self._R = np.asarray(R, dtype=np.float64)

    def matrix(self) -> np.ndarray:
        return self._R


class _Point2D:
    def __init__(self, point_id: int, xy) -> None:
        self.point3D_id = int(point_id)
        self.xy = np.asarray(xy, dtype=np.float64)

    def has_point3D(self) -> bool:
        return self.point3D_id >= 0


class _Image:
    def __init__(self, name: str, points: list[_Point2D], *, t=(0.0, 0.0, 0.0), R=None) -> None:
        self.name = name
        self.camera_id = 1
        self.image_id = abs(hash(name)) % 10000
        self.points2D = points
        self._rigid = _Rigid(np.eye(3) if R is None else R, t)

    def cam_from_world(self):  # pycolmap 4.2 exposes it as a method
        return self._rigid


class _Camera:
    def __init__(self) -> None:
        self.camera_id = 1

    def calibration_matrix(self):
        return K


class _Point3D:
    def __init__(self, xyz) -> None:
        self.xyz = np.asarray(xyz, dtype=np.float64)


class _Recon:
    def __init__(self, images: list[_Image], points: dict[int, _Point3D]) -> None:
        self.images = {image.image_id: image for image in images}
        self.cameras = {1: _Camera()}
        self.points3D = points

    def find_image_with_name(self, name: str):
        return next((image for image in self.images.values() if image.name == name), None)


def _identity_payload(views: list[tuple[str, str, list[float] | None, float]]) -> dict:
    return {
        "schema_version": 1,
        "seed": {"image_name": "seed.jpg", "box": BOX, "view_id": 0},
        "views": [
            {
                "view_id": index,
                "image_name": name,
                "decision": decision,
                "reason": None if decision == ACCEPTED else "weak_local_verification",
                "box": box,
                "score": 0.5,
                "evidence": {"appearance": appearance, "local_inliers": 5, "tracks": None},
            }
            for index, (name, decision, box, appearance) in enumerate(views)
        ],
    }


def _candidates_payload(names: list[str]) -> dict:
    return {
        "schema_version": 1,
        "views": [
            {
                "view_id": index,
                "image_name": name,
                "image_width": 100,
                "image_height": 80,
                "candidates": [{"box": BOX, "score": 0.8, "label": "statue", "candidate_index": 0}],
            }
            for index, name in enumerate(names)
        ],
    }


def _object_points(n: int = 6, xyz=(0.0, 0.0, 5.0)) -> dict[int, _Point3D]:
    return {pid: _Point3D(xyz) for pid in range(1, n + 1)}


# -- core geometry -------------------------------------------------------------------------------


def test_candidate_with_shared_tracks_is_accepted() -> None:
    recon = _Recon(
        [
            _Image("seed.jpg", [_Point2D(pid, (50, 40)) for pid in range(1, 7)]),
            _Image("good.jpg", [_Point2D(pid, (52, 41)) for pid in range(1, 7)]),
        ],
        _object_points(),
    )
    identity = _identity_payload(
        [("seed.jpg", ACCEPTED, BOX, 1.0), ("good.jpg", AMBIGUOUS, BOX, 0.92)]
    )
    payload = recheck(
        identity=identity,
        candidates=_candidates_payload(["seed.jpg", "good.jpg"]),
        reconstruction=recon,
        min_track_overlap=3,
        min_box_agreement=0.5,
    )
    row = next(r for r in payload["views"] if r["image_name"] == "good.jpg")
    assert row["decision"] == ACCEPTED
    assert row["recheck"]["track_overlap"] == 6
    assert row["recheck"]["projected_ratio"] == pytest.approx(1.0)
    assert row["decision_pre_sfm"] == AMBIGUOUS
    assert payload["counts"]["newly_accepted"] == 1
    assert changed_views(identity, payload) == ["good.jpg"]


def test_second_instance_with_no_shared_tracks_is_rejected_despite_appearance() -> None:
    """Same category, same appearance, different physical object: no shared object tracks."""
    recon = _Recon(
        [
            _Image("seed.jpg", [_Point2D(pid, (50, 40)) for pid in range(1, 7)]),
            _Image("impostor.jpg", [_Point2D(pid, (50, 40)) for pid in range(7, 13)]),
        ],
        {**_object_points(), **{pid: _Point3D((20.0, 0.0, 5.0)) for pid in range(7, 13)}},
    )
    identity = _identity_payload(
        [("seed.jpg", ACCEPTED, BOX, 1.0), ("impostor.jpg", AMBIGUOUS, BOX, 0.97)]
    )
    payload = recheck(
        identity=identity,
        candidates=_candidates_payload(["seed.jpg", "impostor.jpg"]),
        reconstruction=recon,
        min_track_overlap=3,
    )
    row = next(r for r in payload["views"] if r["image_name"] == "impostor.jpg")
    assert row["decision"] == REJECTED
    assert row["reason"] == "no_shared_tracks"
    assert row["evidence"]["appearance"] == 0.97  # appearance was high; it was not used
    assert payload["counts"]["newly_accepted"] == 0


def test_tracks_agree_but_projection_disagrees_is_ambiguous() -> None:
    """Overlapping observations inside the box, but the camera projects them elsewhere."""
    recon = _Recon(
        [
            _Image("seed.jpg", [_Point2D(pid, (50, 40)) for pid in range(1, 7)]),
            # observations claim the object, the pose is wrong -> projection lands far outside
            _Image("shifty.jpg", [_Point2D(pid, (50, 40)) for pid in range(1, 7)], t=(100.0, 0.0, 0.0)),
        ],
        _object_points(),
    )
    identity = _identity_payload(
        [("seed.jpg", ACCEPTED, BOX, 1.0), ("shifty.jpg", AMBIGUOUS, BOX, 0.9)]
    )
    payload = recheck(
        identity=identity,
        candidates=_candidates_payload(["seed.jpg", "shifty.jpg"]),
        reconstruction=recon,
        min_track_overlap=3,
        min_box_agreement=0.5,
    )
    row = next(r for r in payload["views"] if r["image_name"] == "shifty.jpg")
    assert row["decision"] == AMBIGUOUS
    assert row["reason"] == "tracks_overlap_but_projection_disagrees"
    assert row["recheck"]["track_overlap"] == 6
    assert row["recheck"]["projected_ratio"] < 0.5


def test_evaluate_candidate_counts_only_tracks_inside_the_box() -> None:
    object_points = {1: np.array([0.0, 0.0, 5.0]), 2: np.array([0.0, 0.0, 5.0])}
    observations = {1: np.array([50.0, 40.0]), 2: np.array([5.0, 5.0])}  # one inside, one outside
    evaluation = evaluate_candidate(
        object_points=object_points,
        view_observations=observations,
        R=np.eye(3),
        t=np.zeros(3),
        K=K,
        box=BOX,
        min_track_overlap=3,
        min_box_agreement=0.5,
    )
    assert evaluation.track_overlap == 1
    assert evaluation.shared_total == 2
    assert evaluation.decision == REJECTED
    assert evaluation.reason == "track_overlap<3"


def test_already_accepted_views_are_re_evaluated_against_the_tracks() -> None:
    """F1: pre-SfM acceptance is not a free pass; the geometric recheck still runs."""
    recon = _Recon(
        [
            _Image("seed.jpg", [_Point2D(pid, (50, 40)) for pid in range(1, 7)]),
            _Image("good.jpg", [_Point2D(pid, (50, 40)) for pid in range(1, 7)]),
        ],
        _object_points(),
    )
    identity = _identity_payload(
        [("seed.jpg", ACCEPTED, BOX, 1.0), ("good.jpg", ACCEPTED, BOX, 0.9)]
    )
    payload = recheck(
        identity=identity, candidates=_candidates_payload(["seed.jpg", "good.jpg"]), reconstruction=recon
    )
    row = next(r for r in payload["views"] if r["image_name"] == "good.jpg")
    assert row["decision"] == ACCEPTED
    assert row["decision_pre_sfm"] == ACCEPTED
    assert row["recheck"]["track_overlap"] == 6  # actually measured, not skipped
    assert "skipped" not in row["recheck"]
    assert changed_views(identity, payload) == []  # re-evaluated, decision unchanged


def test_second_instance_accepted_pre_sfm_is_revoked() -> None:
    """F1: a same-category instance accepted by appearance but sharing no tracks is revoked."""
    recon = _Recon(
        [
            _Image("seed.jpg", [_Point2D(pid, (50, 40)) for pid in range(1, 7)]),
            _Image("impostor.jpg", [_Point2D(pid, (50, 40)) for pid in range(7, 13)]),
        ],
        {**_object_points(), **{pid: _Point3D((20.0, 0.0, 5.0)) for pid in range(7, 13)}},
    )
    identity = _identity_payload(
        [("seed.jpg", ACCEPTED, BOX, 1.0), ("impostor.jpg", ACCEPTED, BOX, 0.97)]
    )
    payload = recheck(
        identity=identity,
        candidates=_candidates_payload(["seed.jpg", "impostor.jpg"]),
        reconstruction=recon,
        min_track_overlap=3,
    )
    row = next(r for r in payload["views"] if r["image_name"] == "impostor.jpg")
    assert row["decision"] == REJECTED
    assert row["decision_pre_sfm"] == ACCEPTED
    assert row["reason"] == "no_shared_tracks"
    assert row["evidence"]["appearance"] == 0.97  # appearance alone never revokes or accepts
    assert payload["counts"]["revoked"] == 1
    assert changed_views(identity, payload) == ["impostor.jpg"]


def test_identity_propagates_through_accepted_views_not_only_the_seed() -> None:
    """A 360 orbit: front views share no tracks with a back-facing seed but do with side views."""
    recon = _Recon(
        [
            _Image("seed.jpg", [_Point2D(pid, (50, 40)) for pid in range(1, 7)]),
            _Image(
                "side.jpg",
                [_Point2D(pid, (50, 40)) for pid in list(range(1, 7)) + list(range(7, 13))],
            ),
            _Image("front.jpg", [_Point2D(pid, (50, 40)) for pid in range(7, 13)]),
        ],
        {
            **{pid: _Point3D((0.0, 0.0, 5.0)) for pid in range(1, 7)},
            **{pid: _Point3D((0.5, 0.0, 5.0)) for pid in range(7, 13)},
        },
    )
    identity = _identity_payload(
        [
            ("seed.jpg", ACCEPTED, BOX, 1.0),
            ("side.jpg", AMBIGUOUS, BOX, 0.8),
            ("front.jpg", AMBIGUOUS, BOX, 0.7),
        ]
    )
    payload = recheck(
        identity=identity,
        candidates=_candidates_payload(["seed.jpg", "side.jpg", "front.jpg"]),
        reconstruction=recon,
        min_track_overlap=3,
        min_box_agreement=0.5,
    )
    rows = {row["image_name"]: row for row in payload["views"]}
    assert rows["side.jpg"]["decision"] == ACCEPTED
    assert rows["side.jpg"]["recheck"]["seed_track_overlap"] == 6
    assert rows["front.jpg"]["decision"] == ACCEPTED
    # the front shares nothing with the seed's back-facing points, everything with the side view
    assert rows["front.jpg"]["recheck"]["seed_track_overlap"] == 0
    assert rows["front.jpg"]["recheck"]["track_overlap"] == 6
    assert rows["front.jpg"]["recheck"]["accepted_via"] == "propagation"
    assert rows["front.jpg"]["recheck"]["propagation_round"] >= 1
    assert payload["recheck"]["newly_accepted_by_propagation"] == 1
    assert payload["counts"]["newly_accepted"] == 2


def test_propagation_can_be_disabled() -> None:
    recon = _Recon(
        [
            _Image("seed.jpg", [_Point2D(pid, (50, 40)) for pid in range(1, 7)]),
            _Image("front.jpg", [_Point2D(pid, (50, 40)) for pid in range(7, 13)]),
        ],
        {
            **{pid: _Point3D((0.0, 0.0, 5.0)) for pid in range(1, 7)},
            **{pid: _Point3D((0.5, 0.0, 5.0)) for pid in range(7, 13)},
        },
    )
    identity = _identity_payload(
        [("seed.jpg", ACCEPTED, BOX, 1.0), ("front.jpg", AMBIGUOUS, BOX, 0.7)]
    )
    payload = recheck(
        identity=identity,
        candidates=_candidates_payload(["seed.jpg", "front.jpg"]),
        reconstruction=recon,
        propagate=False,
    )
    row = next(row for row in payload["views"] if row["image_name"] == "front.jpg")
    assert row["decision"] == REJECTED
    assert payload["recheck"]["propagate"] is False


def test_recheck_refuses_a_seed_without_3d_points() -> None:
    recon = _Recon([_Image("seed.jpg", [_Point2D(-1, (50, 40))])], _object_points())
    identity = _identity_payload([("seed.jpg", ACCEPTED, BOX, 1.0)])
    with pytest.raises(StageError, match="contains no 3D points"):
        recheck(identity=identity, candidates=_candidates_payload(["seed.jpg"]), reconstruction=recon)


# -- changed-only wave + reconcile ---------------------------------------------------------------


def _tree(
    root: Path,
    *,
    names: list[str],
    masked: list[str],
    accepted: list[str],
    drops: dict[str, str] | None = None,
) -> None:
    from PIL import Image

    drops = drops or {}
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    masks = root / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    index_views, viewset_rows, mask_rows, identity_rows = [], [], [], []
    for view_id, name in enumerate(names):
        Image.fromarray(np.full((80, 100, 3), 128, np.uint8), mode="RGB").save(data / name, format="JPEG")
        has_mask = name in masked
        if has_mask:
            Image.fromarray(np.full((80, 100), 255, np.uint8), mode="L").save(masks / f"{Path(name).stem}.png")
        drop_reason = drops.get(name, None if has_mask else "no_mask")
        active = has_mask and name not in drops
        index_views.append(
            {"view_id": view_id, "image_name": name, "image_path": name, "width": 100, "height": 80,
             "sha256": "x", "active": active, "drop_reason": drop_reason,
             "excluded": False, "quality": 1.0, "focal_prior_px": None, "mask": None, "mask_state": None}
        )
        viewset_rows.append(
            {"view_id": view_id, "image_name": name, "active": active,
             "excluded": False, "drop_reason": drop_reason, "mask_state": None}
        )
        mask_rows.append(
            {"view_id": view_id, "image_name": name, "image_width": 100, "image_height": 80,
             "mask_path": f"masks/{Path(name).stem}.png" if has_mask else None,
             "mask_sha256": "sha-" + name if has_mask else None,
             "mask_state": "clean" if has_mask else "absent",
             "drop_reason": None if has_mask else "no_mask", "area_ratio": 0.25,
             "box_ioa": 0.9, "stability_score": 0.95, "temporal_iou": None, "source": "box"}
        )
        identity_rows.append(
            {"view_id": view_id, "image_name": name,
             "decision": "accepted" if name in accepted else "ambiguous",
             "reason": None, "box": BOX, "score": 0.5,
             "evidence": {"appearance": 0.8, "local_inliers": 5, "tracks": None}}
        )
    (root / "datasets").mkdir(parents=True, exist_ok=True)
    (root / "datasets" / "index.json").write_text(
        json.dumps({"schema_version": 1, "dataset": "toy", "created_by": "ingest", "updated_by": [],
                    "views": index_views}), encoding="utf-8")
    (root / "datasets" / "viewset.json").write_text(
        json.dumps({"schema_version": 1, "views": viewset_rows, "counts": {}}), encoding="utf-8")
    (root / "datasets" / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "images": []}), encoding="utf-8")
    (root / "masks" / "masks.json").write_text(
        json.dumps({"schema_version": 1, "views": mask_rows}), encoding="utf-8")
    (root / "detections").mkdir(parents=True, exist_ok=True)
    (root / "detections" / "identity.json").write_text(
        json.dumps({"schema_version": 1, "seed": {"image_name": names[0], "box": BOX},
                    "views": identity_rows, "counts": {}}), encoding="utf-8")


def test_changed_only_wave_touches_only_unmasked_accepted_views(tmp_path, ctx_factory) -> None:
    from obj3d.segment.stage import run as segment_run

    names = ["a.jpg", "b.jpg", "c.jpg"]
    _tree(tmp_path, names=names, masked=["a.jpg"], accepted=["a.jpg", "b.jpg"])
    ctx = ctx_factory(output=tmp_path, overrides={"segment": {"backend": "box", "min_mask_pixels": 10}})
    ctx.data_dir = tmp_path / "data"

    before = json.loads((tmp_path / "masks" / "masks.json").read_text(encoding="utf-8"))
    a_before = next(r for r in before["views"] if r["image_name"] == "a.jpg")

    result = segment_run(ctx.config, ctx, changed_only=True)
    assert result.status == "ok"
    assert result.stats["counters"]["processed"] == 1  # only b.jpg
    after = json.loads((tmp_path / "masks" / "masks.json").read_text(encoding="utf-8"))
    rows = {r["image_name"]: r for r in after["views"]}
    assert rows["a.jpg"]["mask_sha256"] == a_before.get("mask_sha256")  # untouched
    assert rows["b.jpg"]["mask_state"] == "clean"
    # reconcile made the newly masked view usable downstream without re-running preprocess/SfM
    viewset = json.loads((tmp_path / "datasets" / "viewset.json").read_text(encoding="utf-8"))
    vs = {r["image_name"]: r for r in viewset["views"]}
    assert vs["b.jpg"]["active"] is True
    assert vs["b.jpg"]["drop_reason"] is None
    assert viewset["counts"]["usable"] == 2


def test_changed_only_with_nothing_to_do_is_a_noop(tmp_path, ctx_factory) -> None:
    from obj3d.segment.stage import run as segment_run

    _tree(tmp_path, names=["a.jpg"], masked=["a.jpg"], accepted=["a.jpg"])
    ctx = ctx_factory(output=tmp_path, overrides={"segment": {"backend": "box"}})
    ctx.data_dir = tmp_path / "data"
    result = segment_run(ctx.config, ctx, changed_only=True)
    assert result.status == "skipped"
    assert "nothing to re-segment" in result.message


def test_changed_only_clears_a_revoked_view_mask(tmp_path, ctx_factory) -> None:
    """F2: an accepted->rejected view must not keep the mask of its pre-SfM appearance match."""
    from obj3d.segment.stage import run as segment_run

    names = ["a.jpg", "b.jpg", "c.jpg"]
    _tree(tmp_path, names=names, masked=names, accepted=["a.jpg", "b.jpg"])  # c ambiguous after recheck
    ctx = ctx_factory(output=tmp_path, overrides={"segment": {"backend": "box", "min_mask_pixels": 10}})
    ctx.data_dir = tmp_path / "data"

    result = segment_run(ctx.config, ctx, changed_only=True)
    assert result.status == "ok"
    assert result.stats["counters"]["revoked"] == 1
    after = json.loads((tmp_path / "masks" / "masks.json").read_text(encoding="utf-8"))
    rows = {r["image_name"]: r for r in after["views"]}
    assert rows["c.jpg"]["mask_path"] is None
    assert rows["c.jpg"]["mask_state"] == "absent"
    assert rows["c.jpg"]["drop_reason"] == "identity_revoked"
    assert not (tmp_path / "masks" / "c.png").exists()
    viewset = json.loads((tmp_path / "datasets" / "viewset.json").read_text(encoding="utf-8"))
    c = {r["image_name"]: r for r in viewset["views"]}["c.jpg"]
    assert c["active"] is False
    assert c["drop_reason"] == "identity_revoked"


def test_reconcile_keeps_preprocess_drops_sticky_even_with_masks(tmp_path) -> None:
    """F2: a blurry/duplicate view that still has an old mask is not reactivated."""
    from obj3d.io.index import Index
    from obj3d.preprocess.reconcile import reconcile_viewset

    names = ["a.jpg", "b.jpg", "c.jpg"]
    _tree(
        tmp_path,
        names=names,
        masked=names,
        accepted=names,
        drops={"a.jpg": "blurry", "b.jpg": "duplicate"},
    )
    index = Index.load(tmp_path / "datasets" / "index.json")

    result = reconcile_viewset(tmp_path, index)
    assert result["updated"] is True
    rows = {r["image_name"]: r for r in json.loads((tmp_path / "datasets" / "viewset.json").read_text())["views"]}
    assert rows["a.jpg"]["active"] is False and rows["a.jpg"]["drop_reason"] == "blurry"
    assert rows["b.jpg"]["active"] is False and rows["b.jpg"]["drop_reason"] == "duplicate"
    assert rows["c.jpg"]["active"] is True


def test_reconcile_is_idempotent_and_keeps_unregistered_drops(tmp_path) -> None:
    from obj3d.io.index import Index
    from obj3d.preprocess.reconcile import reconcile_viewset

    _tree(tmp_path, names=["a.jpg", "b.jpg"], masked=["a.jpg"], accepted=["a.jpg", "b.jpg"])
    index = Index.load(tmp_path / "datasets" / "index.json")
    b = index.by_name("b.jpg")
    b.active = False
    b.drop_reason = "unregistered"
    index.save(tmp_path / "datasets" / "index.json")

    first = reconcile_viewset(tmp_path, index)
    assert first["updated"] is True
    # b.jpg's reason is corrected from "no_mask" to the sticky "unregistered"
    assert first["changed"] == ["b.jpg"]
    rows = {r["image_name"]: r for r in json.loads((tmp_path / "datasets" / "viewset.json").read_text())["views"]}
    assert rows["a.jpg"]["active"] is True
    assert rows["b.jpg"]["drop_reason"] == "unregistered"

    second = reconcile_viewset(tmp_path, index)
    assert second["updated"] is True
    assert second["changed"] == []
    assert second["counts"] == first["counts"]
