"""Ingest on a generated fixture: real EXIF, real duplicates, real manifest/index.

The fixture has 4 image files: IMG_0001 (orientation 6), IMG_0002 (orientation 1),
IMG_0003 (pixel-identical to IMG_0001), broken.jpg (not a JPEG). Plus notes.txt which must be
ignored by discovery.
"""

from __future__ import annotations

import json

import pytest

from obj3d.ingest.stage import discover_images, run
from obj3d.io.alignment import check_consistency
from obj3d.io.index import Index


def test_discover_ignores_non_images_and_sorts(tmp_path) -> None:
    (tmp_path / "b.JPG").write_bytes(b"x")
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("no", encoding="utf-8")
    found = discover_images(tmp_path, formats=[".jpg"], recursive=True)
    assert [p.name for p in found] == ["a.jpg", "b.JPG"]


def test_ingest_writes_valid_manifest_and_index(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(data=tiny_dataset)
    result = run(ctx.config, ctx)

    assert result.status == "ok"
    manifest_path = ctx.output_root / "datasets" / "manifest.json"
    index_path = ctx.output_root / "datasets" / "index.json"
    assert manifest_path.is_file() and index_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = {row["image_name"] for row in manifest["images"]}
    assert names == {"IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg", "broken.jpg"}
    assert manifest["counts"]["discovered"] == 4
    assert manifest["counts"]["used"] == 3
    assert manifest["counts"]["rejected"] == 1
    broken = next(r for r in manifest["images"] if r["image_name"] == "broken.jpg")
    assert broken["status"] == "rejected"

    index = Index.load(index_path)
    assert index.names() == ["IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg"]
    assert all(v.active for v in index.views)
    index.assert_invariants()


def test_ingest_applies_exif_orientation_to_reported_size(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(data=tiny_dataset)
    run(ctx.config, ctx)
    index = Index.load(ctx.output_root / "datasets" / "index.json")
    rotated = index.by_name("IMG_0001.jpg")
    upright = index.by_name("IMG_0002.jpg")
    # file is 1024x768; orientation 6 rotates it, so the *displayed* size is 768x1024
    assert (rotated.width, rotated.height) == (768, 1024)
    assert (upright.width, upright.height) == (1024, 768)


def test_ingest_groups_pixel_identical_duplicates(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(data=tiny_dataset)
    run(ctx.config, ctx)
    manifest = json.loads((ctx.output_root / "datasets" / "manifest.json").read_text(encoding="utf-8"))
    rows = {r["image_name"]: r for r in manifest["images"]}
    assert rows["IMG_0003.jpg"]["duplicate_of"] == "IMG_0001.jpg"
    assert rows["IMG_0001.jpg"]["duplicate_group"] == rows["IMG_0003.jpg"]["duplicate_group"]
    assert rows["IMG_0002.jpg"]["duplicate_of"] is None
    assert manifest["counts"]["duplicate_groups"] == 2  # {1,3} and {2}


def test_ingest_records_quality_and_hashes(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(data=tiny_dataset)
    run(ctx.config, ctx)
    manifest = json.loads((ctx.output_root / "datasets" / "manifest.json").read_text(encoding="utf-8"))
    row = next(r for r in manifest["images"] if r["image_name"] == "IMG_0002.jpg")
    assert len(row["sha256"]) == 64
    assert row["blur"]["laplacian_var"] >= 0
    assert 0.0 <= row["exposure"]["mean"] <= 1.0
    assert 0.0 <= row["quality"] <= 1.0
    assert len(row["phash"]) == 16


def test_ingest_writes_stats_with_views_used(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(data=tiny_dataset)
    run(ctx.config, ctx)
    stats = json.loads((ctx.output_root / "datasets" / "stats.json").read_text(encoding="utf-8"))
    assert stats["stage"] == "ingest"
    assert stats["status"] == "ok"
    assert stats["counters"]["used"] == 3
    assert sorted(stats["views_used"]) == ["IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg"]
    assert stats["views_excluded"] == []
    assert stats["config_hash"].startswith("sha256:")
    # the meter must have measured something real, not a placeholder
    assert stats["runtime_s"] > 0
    assert stats["peak_rss_mb"] and stats["peak_rss_mb"] > 10
    assert (ctx.output_root / "run_manifest.json").is_file()


def test_ingest_output_is_consistent(tiny_dataset, ctx_factory) -> None:
    ctx = ctx_factory(data=tiny_dataset)
    run(ctx.config, ctx)
    assert check_consistency(ctx.output_root) == []


def test_ingest_limit_restricts_discovery(tiny_dataset, ctx_factory) -> None:
    # discovery order is case-insensitive by name: broken.jpg, IMG_0001, IMG_0002, IMG_0003
    ctx = ctx_factory(data=tiny_dataset, overrides={"ingest": {"limit": 3}})
    run(ctx.config, ctx)
    index = Index.load(ctx.output_root / "datasets" / "index.json")
    assert index.num_views == 2  # broken.jpg is not a view


def test_ingest_fails_when_nothing_is_usable(tmp_path, ctx_factory) -> None:
    from obj3d.errors import StageError

    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "bad.jpg").write_bytes(b"nope")
    ctx = ctx_factory(data=tmp_path / "images")
    with pytest.raises(StageError, match="every discovered image was rejected"):
        run(ctx.config, ctx)


def test_ingest_never_modifies_the_input(tiny_dataset, ctx_factory) -> None:
    before = {p.name: p.stat().st_size for p in tiny_dataset.rglob("*") if p.is_file()}
    ctx = ctx_factory(data=tiny_dataset)
    run(ctx.config, ctx)
    after = {p.name: p.stat().st_size for p in tiny_dataset.rglob("*") if p.is_file()}
    assert before == after
