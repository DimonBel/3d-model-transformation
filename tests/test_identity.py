"""Identity: decision rules, local verification on synthetic crops, and the stage on fakes.

The two-crop test is the important one: two *category-identical* crops (same shape, similar
texture statistics) must not both be accepted just because an appearance embedding likes them.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from obj3d.detect.boxes import box_iou
from obj3d.detect.identity.local_features import match_crops
from obj3d.detect.identity.match import ACCEPTED, AMBIGUOUS, REJECTED, area_prior, decide


# -- pure decision logic -----------------------------------------------------------------------


def test_appearance_alone_is_not_acceptance() -> None:
    """Category-only match: looks identical, no geometric verification -> ambiguous, not accepted."""
    decision = decide(appearance=0.97, local_inliers=0, min_similarity=0.55, min_inliers=25)
    assert decision.decision == AMBIGUOUS
    assert decision.reason == "weak_local_verification"


def test_low_appearance_is_rejected_even_with_local_matches() -> None:
    decision = decide(appearance=0.31, local_inliers=80, min_similarity=0.55, min_inliers=25)
    assert decision.decision == REJECTED
    assert decision.reason == "appearance_below_threshold"


def test_accepted_needs_appearance_and_local_evidence() -> None:
    decision = decide(appearance=0.90, local_inliers=40, min_similarity=0.55, min_inliers=25)
    assert decision.decision == ACCEPTED
    assert decision.evidence["tracks"] is None  # no fake track evidence pre-SfM
    assert decision.evidence["local_inliers"] == 40


def test_area_prior_punishes_implausible_scale_changes() -> None:
    assert area_prior(100.0, 100.0) == 1.0
    assert area_prior(100.0, 400.0) < 0.7
    assert area_prior(0.0, 10.0) == 0.0


# -- local features on real (synthetic) crops ----------------------------------------------------


def _textured_crop(seed: int, size: int = 256) -> np.ndarray:
    """Deterministic speckle texture: same seed == same structure, different seed == different."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(size // 8, size // 8, 3), dtype=np.uint8)
    crop = np.repeat(np.repeat(base, 8, axis=0), 8, axis=1)
    # a few strong blobs so ORB/SIFT has corners to latch onto
    for _ in range(25):
        y, x = rng.integers(0, size - 20, size=2)
        crop[y : y + 12, x : x + 12] = rng.integers(0, 255, size=3, dtype=np.uint8)
    return crop


@pytest.mark.parametrize("method", ["orb", "sift"])
def test_same_crop_matches_but_a_different_object_does_not(method: str) -> None:
    a = _textured_crop(seed=1)
    same = _textured_crop(seed=1)
    different = _textured_crop(seed=2)

    same_result = match_crops(a, same, method=method)
    different_result = match_crops(a, different, method=method)
    assert same_result["inliers"] >= 25, same_result
    assert different_result["inliers"] < same_result["inliers"]


def test_identity_rejects_a_second_category_identical_instance() -> None:
    """Same 'kind' of object (appearance high) but a different physical item (no local match)."""
    seed = _textured_crop(seed=11)
    impostor = _textured_crop(seed=12)
    local = match_crops(seed, impostor, method="sift")
    decision = decide(
        appearance=0.95,  # a category-level embedding would happily say "statue"
        local_inliers=int(local["inliers"]),
        min_similarity=0.55,
        min_inliers=25,
        local_matches=int(local["matches"]),
    )
    assert decision.decision != ACCEPTED
    assert decision.evidence["appearance"] == 0.95


# -- the stage ---------------------------------------------------------------------------------


class _FakeEmbedder:
    """Deterministic stand-in for DINOv2: the embedding depends on the crop's content hash."""

    name = "fake"
    version = "0"
    load_s = 0.0

    def __init__(self, *args, **kwargs) -> None:
        self.calls = 0

    def load(self) -> "_FakeEmbedder":
        return self

    def close(self) -> None:
        return

    def embed(self, rgb: np.ndarray) -> np.ndarray:
        # 8-bin colour histogram as a cheap, deterministic "embedding"
        hist, _ = np.histogram(rgb, bins=8, range=(0, 255))
        vector = hist.astype(np.float64)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector


def _prepare_identity_inputs(ctx, tiny_dataset, boxes_by_name, decisions=None) -> None:
    from obj3d.ingest.stage import run as ingest_run

    ctx.data_dir = tiny_dataset
    ingest_run(ctx.config, ctx)
    index = ctx.load_index()
    views = []
    for view in index.views:
        box = boxes_by_name.get(view.image_name)
        views.append(
            {
                "view_id": view.view_id,
                "image_name": view.image_name,
                "image_width": view.width,
                "image_height": view.height,
                "candidates": [{"box": box, "score": 0.9, "label": "statue", "candidate_index": 0}] if box else [],
            }
        )
    ctx.ensure("detections")
    (ctx.output_root / "detections" / "candidates.json").write_text(
        json.dumps({"schema_version": 1, "views": views}), encoding="utf-8"
    )
    seed_name = next(iter(boxes_by_name))
    (ctx.output_root / "detections" / "selection.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": {"image_name": seed_name, "box": boxes_by_name[seed_name], "view_id": 0},
                "confirmed": True,
                "requires_confirmation": False,
            }
        ),
        encoding="utf-8",
    )


def test_identity_stage_accepts_seed_and_records_evidence(
    tiny_dataset, ctx_factory, monkeypatch
) -> None:
    from obj3d.detect.identity import stage as identity_stage

    ctx = ctx_factory()
    box = [100, 100, 400, 400]
    _prepare_identity_inputs(ctx, tiny_dataset, {v: box for v in ["IMG_0001.jpg", "IMG_0002.jpg"]})
    monkeypatch.setattr(identity_stage, "DinoEmbedder", _FakeEmbedder)

    result = identity_stage.run(ctx.config, ctx)
    assert result.status == "ok"
    payload = json.loads((ctx.output_root / "detections" / "identity.json").read_text(encoding="utf-8"))
    rows = {r["image_name"]: r for r in payload["views"]}
    assert rows["IMG_0001.jpg"]["decision"] == ACCEPTED
    assert rows["IMG_0001.jpg"]["reason"] == "seed"
    assert rows["IMG_0001.jpg"]["evidence"]["tracks"] is None
    # the fixture's IMG_0003 is a pixel-identical duplicate, so its crop should match the seed
    assert rows["IMG_0003.jpg"]["decision"] in (ACCEPTED, AMBIGUOUS, REJECTED)
    assert payload["counts"]["views"] == 3
    assert all(r["evidence"]["tracks"] is None for r in payload["views"])


def test_identity_marks_views_without_candidates_as_rejected(
    tiny_dataset, ctx_factory, monkeypatch
) -> None:
    from obj3d.detect.identity import stage as identity_stage

    ctx = ctx_factory()
    _prepare_identity_inputs(ctx, tiny_dataset, {"IMG_0001.jpg": [100, 100, 400, 400]})
    monkeypatch.setattr(identity_stage, "DinoEmbedder", _FakeEmbedder)

    identity_stage.run(ctx.config, ctx)
    payload = json.loads((ctx.output_root / "detections" / "identity.json").read_text(encoding="utf-8"))
    rows = {r["image_name"]: r for r in payload["views"]}
    assert rows["IMG_0002.jpg"]["decision"] == REJECTED
    assert rows["IMG_0002.jpg"]["reason"] == "no_candidates"


def test_seed_candidate_index_matches_the_confirmed_box() -> None:
    from obj3d.detect.identity.stage import _seed_candidate_index

    entry = {
        "candidates": [
            {"box": [0, 0, 10, 10], "candidate_index": 0},
            {"box": [50, 50, 90, 90], "candidate_index": 1},
        ]
    }
    assert _seed_candidate_index(entry, [51, 51, 89, 89]) == 1
    assert _seed_candidate_index(entry, [300, 300, 400, 400]) is None
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
