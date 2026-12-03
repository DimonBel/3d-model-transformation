"""index.json: append-only view order, active/drop_reason flags, held-out flag (F2/F5)."""

from __future__ import annotations

import pytest

from obj3d.io.index import DROP_REASONS, Index, View


def _index() -> Index:
    return Index.build(
        "scene",
        [
            ("b.jpg", "b.jpg", 640, 480, "sha-b", 500.0),
            ("a.jpg", "a.jpg", 640, 480, "sha-a", None),
            ("c.jpg", "c.jpg", 800, 600, "sha-c", 700.0),
        ],
    )


def test_build_orders_by_name_and_numbers_views_densely() -> None:
    index = _index()
    assert [v.image_name for v in index.views] == ["a.jpg", "b.jpg", "c.jpg"]
    assert [v.view_id for v in index.views] == [0, 1, 2]
    index.assert_invariants()


def test_save_load_roundtrip(tmp_path) -> None:
    index = _index()
    path = index.save(tmp_path / "index.json")
    again = Index.load(path)
    assert again.names() == index.names()
    assert again.views[1].focal_prior_px == 500.0
    assert again.views[0].focal_prior_px is None


def test_deactivate_requires_a_known_reason_and_keeps_the_row() -> None:
    index = _index()
    index.deactivate("b.jpg", "duplicate")
    assert len(index.views) == 3  # nothing removed
    assert index.by_name("b.jpg").active is False
    assert index.by_name("b.jpg").drop_reason == "duplicate"
    assert "duplicate" in DROP_REASONS
    with pytest.raises(ValueError, match="unknown drop reason"):
        index.deactivate("a.jpg", "because")


def test_inactive_without_reason_is_invalid() -> None:
    index = _index()
    index.views[0].active = False
    with pytest.raises(ValueError, match="inactive without a drop_reason"):
        index.assert_invariants()


def test_duplicate_names_and_dense_ids_are_rejected() -> None:
    index = _index()
    index.views[1].image_name = "a.jpg"
    with pytest.raises(ValueError, match="duplicate image_name"):
        index.assert_invariants()

    index = _index()
    index.views[2].view_id = 7
    with pytest.raises(ValueError, match="dense 0..N-1"):
        index.assert_invariants()


def test_mark_excluded_keeps_views_active_for_cameras() -> None:
    index = _index()
    index.mark_excluded(["b.jpg"])
    view = index.by_name("b.jpg")
    assert view.excluded is True
    # still active and without a drop reason: SfM registers held-out views (PROTOCOL §3.2)
    assert view.active is True
    assert view.drop_reason is None
    assert [v.image_name for v in index.effective(["b.jpg"])] == ["a.jpg", "c.jpg"]
    index.assert_invariants()


def test_mark_excluded_rejects_unknown_names() -> None:
    with pytest.raises(KeyError, match="not in index"):
        _index().mark_excluded(["nope.jpg"])


def test_view_from_dict_tolerates_extra_keys() -> None:
    view = View.from_dict(
        {
            "view_id": 0,
            "image_name": "a.jpg",
            "image_path": "a.jpg",
            "width": 10,
            "height": 10,
            "sha256": "x",
            "future_field": "ignored",
        }
    )
    assert view.image_name == "a.jpg"
