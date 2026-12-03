"""Segmentation: mask QA states, masks.json schema, absent/held-out handling."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from obj3d.segment.qa import ABSENT, CLEAN, OCCLUDED, PARTIAL, mask_metrics, state_for, temporal_iou


def _blank(width: int = 200, height: int = 200) -> np.ndarray:
    return np.zeros((height, width), dtype=np.uint8)


def _rect(width: int, height: int, box) -> np.ndarray:
    mask = _blank(width, height)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = 255
    return mask


# -- QA states -----------------------------------------------------------------------------------


def test_empty_mask_is_absent() -> None:
    state, reason = state_for(_blank(), box=[10, 10, 50, 50], min_mask_pixels=100)
    assert (state, reason) == (ABSENT, "empty_mask")


def test_tiny_mask_is_absent() -> None:
    mask = _rect(200, 200, (10, 10, 20, 20))  # 100 px
    state, reason = state_for(mask, box=[10, 10, 20, 20], min_mask_pixels=500)
    assert state == ABSENT
    assert reason and reason.startswith("mask_too_small")


def test_clean_interior_mask() -> None:
    mask = _rect(200, 200, (50, 50, 150, 150))
    state, reason = state_for(mask, box=[50, 50, 150, 150], min_mask_pixels=100)
    assert (state, reason) == (CLEAN, None)


def test_border_touching_mask_is_partial() -> None:
    mask = _rect(200, 200, (0, 50, 100, 150))
    state, reason = state_for(mask, box=[0, 50, 100, 150], min_mask_pixels=100)
    assert (state, reason) == (PARTIAL, "touches_image_border")


def test_mask_with_a_big_hole_is_occluded() -> None:
    mask = _rect(200, 200, (20, 20, 180, 180))
    mask[80:120, 80:120] = 0  # occluder in the middle (40*40=1600 of 25600 ≈ 6% ... see below)
    mask[60:140, 60:140] = 0  # a bigger hole: 80*80 = 6400 of 25600 = 25%
    state, reason = state_for(mask, box=[20, 20, 180, 180], min_mask_pixels=100)
    assert (state, reason) == (OCCLUDED, "interior_holes")


def test_metrics_report_area_and_box_overlap() -> None:
    mask = _rect(200, 200, (50, 50, 150, 150))  # 100x100 = 10000 px
    metrics = mask_metrics(
        mask, box=[50, 50, 150, 150], image_width=200, image_height=200,
        min_mask_pixels=100, box_area_range=(0.35, 1.15),
    )
    assert metrics["state"] == CLEAN
    assert metrics["area_px"] == 10000
    assert metrics["area_ratio"] == pytest.approx(0.25)
    assert metrics["box_ioa"] == pytest.approx(1.0)
    assert metrics["holes_ratio"] == 0.0
    assert metrics["mask_bbox"] == [50.0, 50.0, 150.0, 150.0]


def test_area_vs_box_mismatch_is_reported_not_hidden() -> None:
    mask = _rect(200, 200, (50, 50, 150, 150))
    metrics = mask_metrics(
        mask, box=[0, 0, 200, 200], image_width=200, image_height=200,
        min_mask_pixels=100, box_area_range=(0.35, 1.15),
    )
    assert metrics["state"] == CLEAN  # geometry fact unchanged
    assert metrics["box_ioa"] == pytest.approx(0.25)
    assert metrics["reason"] and "area_vs_box" in metrics["reason"]


def test_temporal_iou_identity_and_disjoint() -> None:
    a = _rect(200, 200, (20, 20, 120, 120))
    b = _rect(200, 200, (20, 20, 120, 120))
    c = _rect(200, 200, (120, 120, 180, 180))
    assert temporal_iou(a, b) == pytest.approx(1.0)
    assert temporal_iou(a, c) == pytest.approx(0.0)
    assert temporal_iou(a, _blank()) is None


# -- the stage with the box fallback ---------------------------------------------------------------


def _prepare_segment_inputs(ctx, tiny_dataset):
    from obj3d.ingest.stage import run as ingest_run

    ctx.data_dir = tiny_dataset
    ingest_run(ctx.config, ctx)
    index = ctx.load_index()
    rows = []
    for view in index.views:
        if view.image_name == "IMG_0002.jpg":  # deliberately not accepted -> ABSENT
            rows.append({"view_id": view.view_id, "image_name": view.image_name,
                         "decision": "rejected", "reason": "no_candidates", "box": None})
            continue
        rows.append(
            {
                "view_id": view.view_id,
                "image_name": view.image_name,
                "decision": "accepted",
                "reason": None,
                "candidate_index": 0,
                "box": [
                    view.width * 0.25,
                    view.height * 0.25,
                    view.width * 0.75,
                    view.height * 0.75,
                ],
                "score": 0.9,
                "evidence": {"appearance": 0.9, "local_inliers": 40, "tracks": None},
            }
        )
    ctx.ensure("detections")
    (ctx.output_root / "detections" / "identity.json").write_text(
        json.dumps({"schema_version": 1, "views": rows}), encoding="utf-8"
    )


def test_segment_stage_writes_canonical_masks_and_schema(tiny_dataset, ctx_factory) -> None:
    from obj3d.segment.stage import run as segment_run

    ctx = ctx_factory(overrides={"segment": {"backend": "box", "min_mask_pixels": 100}})
    _prepare_segment_inputs(ctx, tiny_dataset)
    result = segment_run(ctx.config, ctx)
    assert result.status == "ok"

    masks_json = json.loads((ctx.output_root / "masks" / "masks.json").read_text(encoding="utf-8"))
    for key in ("schema_version", "mask_space", "dtype", "foreground_value", "counts", "views"):
        assert key in masks_json
    assert masks_json["mask_space"] == "original_pixels"
    assert masks_json["foreground_value"] == 255

    rows = {r["image_name"]: r for r in masks_json["views"]}
    assert set(rows) == {"IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg"}
    accepted = rows["IMG_0001.jpg"]
    assert accepted["mask_state"] == CLEAN
    assert accepted["source"] == "box"
    mask_path = ctx.output_root / accepted["mask_path"]
    assert mask_path.is_file()
    data = np.asarray(Image.open(mask_path))
    assert data.dtype == np.uint8
    assert set(np.unique(data).tolist()) <= {0, 255}
    assert data.shape == (rows["IMG_0001.jpg"]["image_height"], rows["IMG_0001.jpg"]["image_width"])

    # not-accepted view: absent in masks.json, but still active until preprocess (F5 ownership)
    absent = rows["IMG_0002.jpg"]
    assert absent["mask_state"] == ABSENT
    assert absent["mask_path"] is None
    assert absent["drop_reason"] == "no_mask"
    index = json.loads((ctx.output_root / "datasets" / "index.json").read_text(encoding="utf-8"))
    index_rows = {v["image_name"]: v for v in index["views"]}
    assert index_rows["IMG_0002.jpg"]["active"] is True  # preprocess owns the deactivation
    assert index_rows["IMG_0001.jpg"]["active"] is True


def test_segment_marks_held_out_views_without_masks(tiny_dataset, ctx_factory) -> None:
    from obj3d.segment.stage import run as segment_run

    ctx = ctx_factory(overrides={"segment": {"backend": "box", "min_mask_pixels": 100}}, excluded=("IMG_0003.jpg",))
    _prepare_segment_inputs(ctx, tiny_dataset)
    segment_run(ctx.config, ctx)
    masks_json = json.loads((ctx.output_root / "masks" / "masks.json").read_text(encoding="utf-8"))
    row = {r["image_name"]: r for r in masks_json["views"]}["IMG_0003.jpg"]
    assert row["drop_reason"] == "held_out"
    assert row["mask_state"] is None
    assert row["mask_path"] is None
    # the held-out view keeps its mask out of the run and stays active for SfM
    index = json.loads((ctx.output_root / "datasets" / "index.json").read_text(encoding="utf-8"))
    view = {v["image_name"]: v for v in index["views"]}["IMG_0003.jpg"]
    assert view["active"] is True
    assert view["excluded"] is True


def test_segment_stats_record_device_and_vram(tiny_dataset, ctx_factory) -> None:
    from obj3d.segment.stage import run as segment_run

    ctx = ctx_factory(overrides={"segment": {"backend": "box", "min_mask_pixels": 100}})
    _prepare_segment_inputs(ctx, tiny_dataset)
    segment_run(ctx.config, ctx)
    stats = json.loads((ctx.output_root / "masks" / "stats.json").read_text(encoding="utf-8"))
    assert stats["stage"] == "segment"
    assert "torch_peak_mb" in stats["counters"]
    assert "device" in stats["counters"]
    assert stats["views_excluded"] == []
    assert stats["runtime_s"] > 0
