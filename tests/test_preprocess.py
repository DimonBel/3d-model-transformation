"""Preprocess: held-out resolution, filtering rules, overlap proxy, viewset schema (F2/F5)."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from obj3d.cli import app
from obj3d.errors import ConfigError, StageError
from obj3d.preprocess.overlap import neighbour_counts, similarity

runner = CliRunner()


def _ctx_for(output, data):
    from obj3d.config import load_config
    from obj3d.context import RunContext

    cfg = load_config(use_local=False)
    return RunContext.create(cfg, output_root=output, data_dir=data)


def _run_chain(ctx, tiny_dataset, *, overrides=None):
    """ingest -> detect(--select) -> identity(fake) -> segment(box) -> preprocess."""
    from obj3d.detect.identity import stage as identity_stage
    from obj3d.detect.stage import run as detect_run
    from obj3d.ingest.stage import run as ingest_run
    from obj3d.preprocess.stage import run as preprocess_run
    from obj3d.segment.stage import run as segment_run

    class FakeEmbedder:
        load_s = 0.0

        def __init__(self, *a, **k):
            pass

        def load(self):
            return self

        def close(self):
            return

        def embed(self, rgb):
            import numpy as np

            hist, _ = np.histogram(rgb, bins=8, range=(0, 255))
            vector = hist.astype(float)
            norm = np.linalg.norm(vector)
            return vector / norm if norm else vector

    identity_stage.DinoEmbedder = FakeEmbedder  # monkeypatch by assignment; restored by fixture below
    ctx.data_dir = tiny_dataset
    ingest_run(ctx.config, ctx)
    detect_run(ctx.config, ctx, select="IMG_0001.jpg:100,100,400,400")
    identity_stage.run(ctx.config, ctx)
    segment_run(ctx.config, ctx)
    return preprocess_run(ctx.config, ctx)


@pytest.fixture(autouse=True)
def _restore_embedder():
    from obj3d.detect.identity import stage as identity_stage

    original = identity_stage.DinoEmbedder
    yield
    identity_stage.DinoEmbedder = original


def _viewset(ctx) -> dict:
    return json.loads((ctx.output_root / "datasets" / "viewset.json").read_text(encoding="utf-8"))


# -- overlap proxy ---------------------------------------------------------------------------


def test_similarity_is_one_minus_hamming_over_64() -> None:
    assert similarity("0000000000000000", "0000000000000000") == 1.0
    assert similarity("0000000000000000", "ffffffffffffffff") == 0.0
    assert similarity("0000000000000000", "000000000000000f") == pytest.approx(60 / 64)


def test_neighbour_counts_respect_the_threshold() -> None:
    hashes = {"a": "0" * 16, "b": "0" * 16, "c": "f" * 16}
    counts, best = neighbour_counts(hashes, similarity_min=0.9)
    assert counts["a"] == 1 and counts["b"] == 1
    assert counts["c"] == 0
    assert best["c"] == 0.0


# -- the stage --------------------------------------------------------------------------------


def test_preprocess_writes_a_valid_viewset(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(
        overrides={"preprocess": {"min_views": 1, "overlap": {"enabled": True, "min_neighbours": 0}},
                   "segment": {"backend": "box", "min_mask_pixels": 100}}
    )
    result = _run_chain(ctx, tiny_dataset)
    assert result.status == "ok"

    viewset = _viewset(ctx)
    for key in ("schema_version", "counts", "views", "overlap", "views_file_sha256"):
        assert key in viewset
    assert viewset["overlap"]["method"] == "phash_hamming_proxy"
    assert "limits" in viewset["overlap"]
    rows = {row["image_name"]: row for row in viewset["views"]}
    assert set(rows) == {"IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg"}
    for row in rows.values():
        for key in ("view_id", "image_name", "excluded", "drop_reason", "active"):
            assert key in row
    # counts must agree with the rows
    assert viewset["counts"]["total"] == len(rows)
    assert viewset["counts"]["active"] == sum(1 for r in rows.values() if r["active"])
    assert viewset["counts"]["excluded"] == sum(1 for r in rows.values() if r["excluded"])


def test_preprocess_deactivates_absent_views(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(
        overrides={"preprocess": {"min_views": 1, "overlap": {"enabled": False}},
                   "segment": {"backend": "box", "min_mask_pixels": 100}}
    )
    _run_chain(ctx, tiny_dataset)
    viewset = _viewset(ctx)
    rows = {row["image_name"]: row for row in viewset["views"]}
    # only IMG_0001 was selected -> the other views have no accepted mask -> absent
    assert rows["IMG_0002.jpg"]["active"] is False
    assert rows["IMG_0002.jpg"]["drop_reason"] == "no_mask"
    assert rows["IMG_0001.jpg"]["active"] is True


def test_preprocess_marks_held_out_views_excluded_but_keeps_them_active(
    tiny_dataset, ctx_factory
) -> None:
    ctx = ctx_factory(
        overrides={"preprocess": {"min_views": 1, "overlap": {"enabled": False}},
                   "segment": {"backend": "box", "min_mask_pixels": 100}},
        excluded=("IMG_0003.jpg",),
    )
    _run_chain(ctx, tiny_dataset)
    viewset = _viewset(ctx)
    rows = {row["image_name"]: row for row in viewset["views"]}
    held = rows["IMG_0003.jpg"]
    assert held["excluded"] is True
    assert held["drop_reason"] == "held_out"
    assert held["active"] is True  # SfM still registers it (F2)
    assert viewset["counts"]["excluded"] == 1
    assert "IMG_0003.jpg" not in [r["image_name"] for r in viewset["views"] if r["active"] and not r["excluded"]]


def test_preprocess_rejects_an_unknown_excluded_name(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(
        overrides={"preprocess": {"min_views": 1, "overlap": {"enabled": False}},
                   "segment": {"backend": "box", "min_mask_pixels": 100}},
        excluded=("does_not_exist.jpg",),
    )
    with pytest.raises(ConfigError, match="not in index.json"):
        _run_chain(ctx, tiny_dataset)


def test_preprocess_cli_unknown_views_file_entry_exits_two(tiny_dataset, tmp_path) -> None:
    from obj3d.ingest.stage import run as ingest_run

    out = tmp_path / "out"
    ctx = _ctx_for(out, tiny_dataset)
    ingest_run(ctx.config, ctx)
    views_file = tmp_path / "heldout.txt"
    views_file.write_text("# held out\nnope.jpg\n", encoding="utf-8")
    result = runner.invoke(
        app,
        ["preprocess", "--input", str(tiny_dataset), "--output", str(out),
         "--views-file", str(views_file)],
    )
    assert result.exit_code == 2, result.output
    assert "nope.jpg" in result.output or "not in index" in result.output


def test_preprocess_drops_duplicates_and_blur(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(
        overrides={
            "ingest": {"blur_laplacian_min": 1e9},  # everything is "blurry"
            "preprocess": {"min_views": 1, "overlap": {"enabled": False}},
            "segment": {"backend": "box", "min_mask_pixels": 100},
        }
    )
    with pytest.raises(StageError, match="usable views"):
        _run_chain(ctx, tiny_dataset)
    viewset = _viewset(ctx)
    reasons = {row["drop_reason"] for row in viewset["views"]}
    assert "blurry" in reasons


def test_preprocess_is_idempotent(tiny_dataset, ctx_factory) -> None:
    """A second run must not treat its own previous drops as input (it did once on Ignatius)."""
    from obj3d.preprocess.stage import run as preprocess_run

    ctx = ctx_factory(
        overrides={"preprocess": {"min_views": 1, "overlap": {"enabled": False}},
                   "segment": {"backend": "box", "min_mask_pixels": 100}}
    )
    _run_chain(ctx, tiny_dataset)
    first = _viewset(ctx)
    preprocess_run(ctx.config, ctx)
    second = _viewset(ctx)
    assert first["counts"] == second["counts"]
    assert [r["active"] for r in first["views"]] == [r["active"] for r in second["views"]]


def test_overlap_proxy_is_advisory_by_default(tiny_dataset, ctx_factory) -> None:
    """pHash cannot decide coverage; with drop_low_overlap=false it only records the flag."""
    ctx = ctx_factory(
        overrides={
            "preprocess": {
                "min_views": 1,
                "overlap": {"enabled": True, "similarity_min": 1.01, "min_neighbours": 5,
                            "drop_low_overlap": False},
            },
            "segment": {"backend": "box", "min_mask_pixels": 100},
        }
    )
    _run_chain(ctx, tiny_dataset)
    viewset = _viewset(ctx)
    assert all("overlap_ok" in row for row in viewset["views"])
    # no view was dropped for overlap, whatever the proxy said
    assert "low_overlap" not in viewset["counts"]["dropped"]
    assert viewset["overlap"]["min_neighbours"] == 5
    assert "limits" in viewset["overlap"]
    from obj3d.preprocess.stage import run as preprocess_run

    ctx = ctx_factory(
        overrides={"preprocess": {"min_views": 1, "overlap": {"enabled": False}},
                   "segment": {"backend": "box", "min_mask_pixels": 100}}
    )
    # build a valid chain, then corrupt the masks.json size for one view
    _run_chain(ctx, tiny_dataset)
    masks_path = ctx.output_root / "masks" / "masks.json"
    payload = json.loads(masks_path.read_text(encoding="utf-8"))
    for row in payload["views"]:
        if row["image_name"] == "IMG_0001.jpg":
            row["image_width"] = row["image_width"] + 10
    masks_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(StageError, match="alignment"):
        preprocess_run(ctx.config, ctx)
