"""Runner: view selection, ReconstructionInput assembly, pose verification (ARCHITECTURE ??3.1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from obj3d.errors import StageError
from obj3d.reconstruction.runner import build_input, select_views

CUBE_PLY = Path("output/_fixtures/cube.ply")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_outputs(
    root: Path,
    *,
    names: list[str] | None = None,
    inactive: set[str] = frozenset(),
    excluded: set[str] = frozenset(),
    unregistered: set[str] = frozenset(),
    no_mask: set[str] = frozenset(),
) -> list[str]:
    """A miniature but complete output tree: index, viewset, masks.json, camera_models.json."""
    names = names or [f"IMG_{i:04d}.jpg" for i in range(1, 7)]
    data_root = root / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    masks_dir = root / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    index_views = []
    for view_id, name in enumerate(names):
        (data_root / name).write_bytes(b"jpeg")
        index_views.append(
            {
                "view_id": view_id,
                "image_name": name,
                "image_path": name,
                "width": 100,
                "height": 80,
                "sha256": "x",
                "active": name not in inactive,
                "drop_reason": None,
                "excluded": name in excluded,
                "quality": 1.0,
                "focal_prior_px": None,
                "mask": None,
                "mask_state": None,
            }
        )
    _write_json(
        root / "datasets" / "index.json",
        {"schema_version": 1, "dataset": "toy", "created_by": "ingest", "updated_by": [],
         "views": index_views},
    )

    viewset_rows, mask_rows, camera_rows = [], [], []
    for view in index_views:
        name = view["image_name"]
        state = "absent" if name in no_mask else "clean"
        mask_path = None
        if state != "absent":
            mask_file = masks_dir / f"{Path(name).stem}.png"
            from PIL import Image

            Image.fromarray(np.full((80, 100), 255, dtype=np.uint8), mode="L").save(mask_file)
            mask_path = mask_file.relative_to(root).as_posix()
        viewset_rows.append(
            {
                "view_id": view["view_id"], "image_name": name, "active": name not in inactive,
                "excluded": name in excluded,
                "drop_reason": (
                    "held_out" if name in excluded
                    else "blurry" if name in inactive
                    else "no_mask" if name in no_mask else None
                ),
            }
        )
        mask_rows.append(
            {"view_id": view["view_id"], "image_name": name, "mask_state": state,
             "mask_path": mask_path, "area_ratio": 0.1}
        )
        if name not in unregistered:
            camera_rows.append(
                {
                    "view_id": view["view_id"], "image_id": view["view_id"] + 1, "camera_id": 1,
                    "image_name": name, "width": 100, "height": 80, "model": "PINHOLE",
                    "K": [[50.0, 0, 50.0], [0, 50.0, 40.0], [0, 0, 1]],
                    "distortion": [], "R_wc": np.eye(3).tolist(), "t_wc": [0.0, 0.0, 1.0],
                    "registered": True, "active": True, "mean_reproj_err_px": 0.5,
                    "num_points3d": 100,
                }
            )
    _write_json(
        root / "datasets" / "viewset.json",
        {"schema_version": 1, "views": viewset_rows, "counts": {}},
    )
    _write_json(root / "masks" / "masks.json", {"schema_version": 1, "views": mask_rows})
    _write_json(
        root / "cameras" / "camera_models.json",
        {"schema_version": 1, "extrinsic_convention": "world_to_cam", "views": camera_rows,
         "unregistered": [{"image_name": n} for n in unregistered]},
    )
    _write_json(root / "datasets" / "manifest.json", {"schema_version": 1, "images": []})
    return names


def _write_sparse_model(directory: Path, names: list[str], *, rotations: list[np.ndarray] | None = None,
                        translations: list[np.ndarray] | None = None) -> Path:
    """Write a minimal COLMAP *text* model (readable by pycolmap) for the given images."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cameras.txt").write_text("1 PINHOLE 100 80 50 50 50 40\n", encoding="utf-8")
    lines = []
    for index, name in enumerate(names):
        rotation = np.eye(3) if rotations is None else rotations[index]
        translation = np.zeros(3) if translations is None else translations[index]
        quat = _quaternion_from_matrix(rotation)
        lines.append(
            f"{index + 1} {quat[0]:.12f} {quat[1]:.12f} {quat[2]:.12f} {quat[3]:.12f} "
            f"{translation[0]:.12f} {translation[1]:.12f} {translation[2]:.12f} 1 {name}"
        )
        lines.append("")
    (directory / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / "points3D.txt").write_text("", encoding="utf-8")
    return directory


def _quaternion_from_matrix(R: np.ndarray) -> tuple[float, float, float, float]:
    """(qw, qx, qy, qz) for a rotation matrix (Shepperd's method)."""
    m = np.asarray(R, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        return (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    if m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)


def _index(root: Path):
    from obj3d.io.index import Index

    return Index.load(root / "datasets" / "index.json")


def test_selection_drops_excluded_unregistered_absent_and_inactive(tmp_path) -> None:
    names = _make_outputs(
        tmp_path,
        inactive={"IMG_0003.jpg"},
        excluded={"IMG_0002.jpg"},
        unregistered={"IMG_0004.jpg"},
        no_mask={"IMG_0005.jpg"},
    )
    viewset = json.loads((tmp_path / "datasets" / "viewset.json").read_text(encoding="utf-8"))
    masks = json.loads((tmp_path / "masks" / "masks.json").read_text(encoding="utf-8"))
    cameras = json.loads((tmp_path / "cameras" / "camera_models.json").read_text(encoding="utf-8"))

    selection = select_views(
        index=_index(tmp_path), viewset=viewset, masks=masks, cameras=cameras,
        data_root=tmp_path / "data", output_root=tmp_path,
    )
    assert [v.image_name for v in selection.views] == ["IMG_0001.jpg", "IMG_0006.jpg"]
    assert selection.original_ids == [0, 5]           # index order preserved
    assert [v.view_id for v in selection.views] == [0, 1]  # dense ids for the contract
    assert selection.counts == {
        "held_out": 1, "inactive:blurry": 1, "no_mask": 1, "unregistered": 1,
    }
    assert selection.excluded == ["IMG_0002.jpg"]


def test_selection_rejects_absent_masks_even_if_active(tmp_path) -> None:
    _make_outputs(tmp_path, no_mask={"IMG_0001.jpg"})
    viewset = json.loads((tmp_path / "datasets" / "viewset.json").read_text(encoding="utf-8"))
    masks = json.loads((tmp_path / "masks" / "masks.json").read_text(encoding="utf-8"))
    cameras = json.loads((tmp_path / "cameras" / "camera_models.json").read_text(encoding="utf-8"))
    selection = select_views(
        index=_index(tmp_path), viewset=viewset, masks=masks, cameras=cameras,
        data_root=tmp_path / "data", output_root=tmp_path,
    )
    assert "IMG_0001.jpg" not in [v.image_name for v in selection.views]
    assert selection.counts["no_mask"] == 1


def _ctx(root: Path, ctx_factory):
    from obj3d.context import RunContext

    ctx = ctx_factory(output=root)
    ctx.data_dir = root / "data"
    return ctx


def test_build_input_sets_sparse_model_dir(tmp_path, ctx_factory) -> None:
    pytest.importorskip("pycolmap")  # the pose check needs the real COLMAP bindings
    names = _make_outputs(tmp_path)
    # the fixture's camera_models.json uses R=I, t=(0,0,1); mirror that in the COLMAP model so
    # the pose check passes and proves it is actually comparing centres
    sparse = _write_sparse_model(
        tmp_path / "cameras" / "sparse" / "0",
        names,
        translations=[np.array([0.0, 0.0, 1.0])] * len(names),
    )
    ctx = _ctx(tmp_path, ctx_factory)

    inp, selection, plan = build_input(ctx.config, ctx, backend_name="photogrammetry")
    assert inp.sparse_model_dir == sparse
    assert "sparse" not in inp.config or "model_dir" not in inp.config.get("sparse", {})  # contract field only
    assert inp.num_views == 6
    assert inp.views[0].image_path.is_absolute()
    assert inp.views[0].mask_path.is_absolute()
    assert "sparse" not in inp.config or "model_dir" not in inp.config.get("sparse", {})
    assert plan["pose_check"]["checked"] is True  # poses verified against the model


def test_build_input_requires_minimum_views_with_counts(tmp_path, ctx_factory) -> None:
    _make_outputs(tmp_path, names=["IMG_0001.jpg", "IMG_0002.jpg"], unregistered={"IMG_0002.jpg"})
    ctx = _ctx(tmp_path, ctx_factory)
    with pytest.raises(StageError, match="only 1 usable views") as excinfo:
        build_input(ctx.config, ctx, backend_name="photogrammetry", min_views=3)
    assert "unregistered: 1" in str(excinfo.value.detail)


def test_build_input_fails_without_viewset(tmp_path, ctx_factory) -> None:
    _make_outputs(tmp_path)
    (tmp_path / "datasets" / "viewset.json").unlink()
    ctx = _ctx(tmp_path, ctx_factory)
    with pytest.raises(StageError, match="viewset.json missing"):
        build_input(ctx.config, ctx, backend_name="photogrammetry")


def test_pose_check_rejects_a_transposed_rotation(tmp_path, ctx_factory) -> None:
    """Needs pycolmap + a real COLMAP model: the check compares JSON poses to COLMAP centres."""
    pytest.importorskip("pycolmap")
    import pycolmap

    _make_outputs(tmp_path, names=["IMG_0001.jpg", "IMG_0002.jpg"])
    sparse = tmp_path / "cameras" / "sparse" / "0"
    angle = np.deg2rad(30.0)
    rotation = np.array(
        [[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]]
    )
    _write_sparse_model(
        sparse,
        ["IMG_0001.jpg", "IMG_0002.jpg"],
        rotations=[np.eye(3), rotation],
        translations=[np.zeros(3), np.array([-1.0, 0.0, 0.0])],
    )

    reconstruction = pycolmap.Reconstruction(str(sparse))
    rows = {}
    for name in ("IMG_0001.jpg", "IMG_0002.jpg"):
        image = reconstruction.find_image_with_name(name)
        rigid = image.cam_from_world()
        rows[name] = (
            np.asarray(rigid.rotation.matrix(), dtype=np.float64),
            np.asarray(rigid.translation, dtype=np.float64),
        )

    path = tmp_path / "cameras" / "camera_models.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload["views"]:
        R, t = rows[row["image_name"]]
        row["R_wc"] = R.tolist()
        row["t_wc"] = t.tolist()
    path.write_text(json.dumps(payload), encoding="utf-8")

    ctx = _ctx(tmp_path, ctx_factory)
    inp, _, plan = build_input(ctx.config, ctx, backend_name="photogrammetry", min_views=2)
    assert plan["pose_check"]["checked"] is True
    assert inp.num_views == 2

    # transposing R_wc keeps it a valid rotation matrix but moves the camera centre
    for row in payload["views"]:
        if row["image_name"] == "IMG_0002.jpg":
            row["R_wc"] = np.asarray(row["R_wc"], dtype=float).T.tolist()
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(StageError, match="pose check failed"):
        build_input(ctx.config, ctx, backend_name="photogrammetry", min_views=2)


# -- meshing method alias -----------------------------------------------------------------------


def test_delaunay_alias_resolves_to_dense_delaunay() -> None:
    from obj3d.reconstruction.runner import normalise_mesh_method

    config = {"mesh": {"method": "delaunay", "poisson_depth": 9}}
    aliases = normalise_mesh_method(config)
    assert config["mesh"]["method"] == "delaunay_dense"
    assert aliases == {"mesh.method": "delaunay -> delaunay_dense"}


def test_other_mesh_methods_are_untouched() -> None:
    from obj3d.reconstruction.runner import normalise_mesh_method

    for method in ("poisson", "delaunay_dense", "delaunay_sparse", "advancing_front", "auto"):
        config = {"mesh": {"method": method}}
        assert normalise_mesh_method(config) == {}
        assert config["mesh"]["method"] == method
