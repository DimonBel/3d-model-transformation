"""Detection: box contract, rescaling, NMS, seed selection, ambiguity handling."""

from __future__ import annotations

import json

import numpy as np
import pytest

from obj3d.detect.boxes import (
    box_area,
    box_iou,
    clip_box,
    nms,
    parse_select_image,
    rescale_boxes,
    validate_box,
)
from obj3d.detect.selection import choose_seed
from obj3d.errors import NeedsConfirmation, UsageError


# -- box geometry ---------------------------------------------------------------------------


def test_parse_select_accepts_commas_and_spaces() -> None:
    assert parse_select_image("IMG_0001.jpg:1,2,3,4") == ("IMG_0001.jpg", [1.0, 2.0, 3.0, 4.0])
    assert parse_select_image("IMG_0001.jpg: 1 2 3 4") == ("IMG_0001.jpg", [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(UsageError, match="image.jpg:x0,y0,x1,y1"):
        parse_select_image("IMG_0001.jpg")
    with pytest.raises(UsageError, match="needs 4 numbers"):
        parse_select_image("IMG_0001.jpg:1,2,3")


def test_validate_box_rejects_outside_and_degenerate() -> None:
    assert validate_box([0, 0, 10, 10], 20, 20) == [0.0, 0.0, 10.0, 10.0]
    with pytest.raises(UsageError, match="outside"):
        validate_box([0, 0, 21, 10], 20, 20)  # not clipped by default
    assert validate_box([0, 0, 21, 25], 20, 20, clip=True) == [0.0, 0.0, 20.0, 20.0]
    with pytest.raises(UsageError, match="x1>x0"):
        validate_box([10, 10, 10, 20], 20, 20)


def test_clip_box_is_bounded() -> None:
    assert clip_box([-5, -5, 30, 30], 20, 20) == [0.0, 0.0, 20.0, 20.0]


def test_rescale_boxes_maps_detector_space_to_original() -> None:
    # detector ran at 1024x576 on a 1920x1080 image
    out = rescale_boxes([[100, 50, 400, 300]], (1024, 576), (1920, 1080))
    assert out[0] == pytest.approx([187.5, 93.75, 750.0, 562.5])


def test_iou_and_area() -> None:
    assert box_area([0, 0, 10, 10]) == 100.0
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3, rel=1e-6)


def test_nms_keeps_best_and_distinct_boxes() -> None:
    boxes = [
        {"box": [0, 0, 10, 10], "score": 0.9},
        {"box": [1, 1, 11, 11], "score": 0.8},   # overlaps the first -> suppressed
        {"box": [50, 50, 60, 60], "score": 0.7},  # distinct -> kept
    ]
    kept = nms(boxes, 0.5)
    assert [round(k["score"], 2) for k in kept] == [0.9, 0.7]


# -- seed selection ---------------------------------------------------------------------------


def _view(view_id: int, name: str, candidates: list[dict]) -> dict:
    return {
        "view_id": view_id,
        "image_name": name,
        "image_width": 100,
        "image_height": 100,
        "candidates": candidates,
    }


def test_choose_seed_takes_the_highest_score() -> None:
    decision = choose_seed(
        [_view(0, "a.jpg", [{"box": [0, 0, 10, 10], "score": 0.4}]), _view(1, "b.jpg", [{"box": [5, 5, 20, 20], "score": 0.9}])]
    )
    assert decision is not None
    assert decision.image_name == "b.jpg"
    assert decision.requires_confirmation is False


def test_choose_seed_flags_an_ambiguous_second_instance() -> None:
    decision = choose_seed(
        [
            _view(
                0,
                "a.jpg",
                [
                    {"box": [0, 0, 10, 10], "score": 0.90, "candidate_index": 0},
                    {"box": [40, 40, 60, 60], "score": 0.86, "candidate_index": 1},
                ],
            )
        ],
        ambiguous_margin=0.08,
        separation_iou=0.5,
    )
    assert decision is not None
    assert decision.requires_confirmation is True
    assert len(decision.ambiguous) == 1


def test_choose_seed_returns_none_without_candidates() -> None:
    assert choose_seed([_view(0, "a.jpg", [])]) is None


# -- the stage ---------------------------------------------------------------------------------


def _install_fake_detector(monkeypatch, box_fn, scores=(0.9,)):
    """Replace the detector with a deterministic fake returning *detector-space* boxes."""

    class FakeDetector:
        name = "fake"
        model_id = "fake/detector"
        weights_key = None
        load_s = 0.0
        params_m = 0.0

        def load(self):
            return self

        def detect(self, path, prompt):
            from obj3d.io.images import load_rgb

            rgb = load_rgb(path)
            height, width = rgb.shape[:2]
            half = (width // 2, height // 2)  # pretend the model ran at half resolution
            boxes = [box_fn(width, height, i) for i in range(len(scores))]
            det = [[b[0] / 2, b[1] / 2, b[2] / 2, b[3] / 2] for b in boxes]
            return {
                "boxes": det,
                "scores": list(scores),
                "labels": ["statue"] * len(scores),
                "det_size": half,
                "orig_size": (width, height),
                "torch_peak_mb": None,
                "prompt": prompt,
                "model_id": "fake/detector",
                "device": "cpu",
            }

        def close(self):
            return

    monkeypatch.setattr("obj3d.detect.stage.build_backend", lambda *a, **k: FakeDetector())


def _prepare_index(ctx, tiny_dataset):
    from obj3d.ingest.stage import run as ingest_run

    ctx.data_dir = tiny_dataset
    ingest_run(ctx.config, ctx)


def test_detect_stage_writes_original_pixel_boxes(tiny_dataset, ctx_factory, monkeypatch) -> None:
    from obj3d.detect.stage import run as detect_run

    ctx = ctx_factory(
        overrides={"run": {"target": {"prompt": "statue"}}, "detect": {"backend": "grounding_dino"}}
    )
    _prepare_index(ctx, tiny_dataset)
    _install_fake_detector(monkeypatch, lambda w, h, i: [0.2 * w, 0.1 * h, 0.6 * w, 0.9 * h])

    result = detect_run(ctx.config, ctx)
    assert result.status == "ok"
    payload = json.loads((ctx.output_root / "detections" / "candidates.json").read_text(encoding="utf-8"))
    view = payload["views"][0]
    assert view["image_width"] == 768  # EXIF-rotated fixture view
    box = view["candidates"][0]["box"]
    assert box[0] == pytest.approx(0.2 * view["image_width"], abs=1.0)
    assert box[2] == pytest.approx(0.6 * view["image_width"], abs=1.0)
    assert 0 <= box[0] < box[2] <= view["image_width"]

    selection = json.loads((ctx.output_root / "detections" / "selection.json").read_text(encoding="utf-8"))
    assert selection["confirmed"] is True
    assert selection["seed"]["image_name"] in {v["image_name"] for v in payload["views"]}


def test_detect_stage_requires_confirmation_when_two_instances_match(
    tiny_dataset, ctx_factory, monkeypatch
) -> None:
    from obj3d.detect.stage import run as detect_run

    ctx = ctx_factory(overrides={"run": {"target": {"prompt": "statue"}}})
    _prepare_index(ctx, tiny_dataset)
    _install_fake_detector(
        monkeypatch,
        lambda w, h, i: [0.05 * w, 0.05 * h, 0.25 * w, 0.9 * h] if i == 0 else [0.7 * w, 0.05 * h, 0.9 * w, 0.9 * h],
        scores=(0.90, 0.85),
    )
    with pytest.raises(NeedsConfirmation, match="ambiguous"):
        detect_run(ctx.config, ctx)
    selection = json.loads((ctx.output_root / "detections" / "selection.json").read_text(encoding="utf-8"))
    assert selection["requires_confirmation"] is True
    assert selection["confirmed"] is False

    # explicit confirmation resolves it and says who confirmed
    result = detect_run(ctx.config, ctx, assume_yes=True)
    assert result.status == "ok"
    selection = json.loads((ctx.output_root / "detections" / "selection.json").read_text(encoding="utf-8"))
    assert selection["requires_confirmation"] is False
    assert selection["confirmed"] is True


def test_detect_select_bypasses_the_detector(tiny_dataset, ctx_factory) -> None:
    from obj3d.detect.stage import run as detect_run

    ctx = ctx_factory(overrides={"run": {"target": {"prompt": "statue"}}})
    _prepare_index(ctx, tiny_dataset)
    result = detect_run(ctx.config, ctx, select="IMG_0001.jpg:10,20,100,300")
    assert result.status == "ok"
    payload = json.loads((ctx.output_root / "detections" / "candidates.json").read_text(encoding="utf-8"))
    assert payload["model"]["name"] == "manual"
    box = payload["views"][0]["candidates"][0]["box"]
    assert box == [10.0, 20.0, 100.0, 300.0]
    selection = json.loads((ctx.output_root / "detections" / "selection.json").read_text(encoding="utf-8"))
    assert selection["confirmation"]["method"] == "cli_select"


def test_detect_select_rejects_a_box_outside_the_image(tiny_dataset, ctx_factory) -> None:
    from obj3d.detect.stage import run as detect_run

    ctx = ctx_factory()
    _prepare_index(ctx, tiny_dataset)
    with pytest.raises(UsageError, match="outside"):
        detect_run(ctx.config, ctx, select="IMG_0001.jpg:0,0,99999,99999")
