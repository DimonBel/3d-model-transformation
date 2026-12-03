"""Tests for COLMAP textured-PLY -> OBJ/MTL/PNG conversion."""

from __future__ import annotations

from pathlib import Path

from obj3d.reconstruction.backends.photogrammetry.texture import (
    _parse_ascii_textured_ply,
    _write_obj_mtl,
    run_texturing,
)

_PLY = """ply
format ascii 1.0
comment TextureFile texture.png
element vertex 4
property float x
property float y
property float z
element face 2
property list uchar int vertex_indices
property list uchar float texcoord
end_header
0 0 0
1 0 0
1 1 0
0 1 0
3 0 1 2 6 0.1 0.9 0.2 0.9 0.2 0.8
3 0 2 3 6 0.1 0.9 0.2 0.8 0.1 0.8
"""


def test_parse_textured_ply_and_write_obj(tmp_path: Path) -> None:
    ply = tmp_path / "mesh.ply"
    ply.write_text(_PLY, encoding="utf-8")
    parsed = _parse_ascii_textured_ply(ply)
    assert parsed.vertices.shape == (4, 3)
    assert parsed.faces.shape == (2, 3)
    assert parsed.face_uvs.shape == (2, 3, 2)
    assert parsed.texture_file == "texture.png"

    obj = tmp_path / "out.obj"
    mtl = tmp_path / "out.mtl"
    _write_obj_mtl(parsed, obj_path=obj, mtl_path=mtl, texture_name="textured.png")
    obj_text = obj.read_text(encoding="utf-8")
    mtl_text = mtl.read_text(encoding="utf-8")
    assert "mtllib out.mtl" in obj_text
    assert obj_text.count("\nv ") == 6
    assert obj_text.count("\nvt ") == 6
    assert "f 1/1 2/2 3/3" in obj_text
    assert "f 4/4 5/5 6/6" in obj_text
    assert "map_Kd textured.png" in mtl_text
    # COLMAP's top-left V is flipped for OBJ (bottom-left convention)
    assert "vt 0.1 0.1" in obj_text
    assert "vt 0.2 0.1" in obj_text


def test_texturing_disabled(tmp_path: Path) -> None:
    result = run_texturing(
        binary=Path("colmap.exe"),
        runner=None,
        dense_dir=tmp_path / "dense",
        mesh_path=tmp_path / "mesh.ply",
        cfg={"enabled": False},
        out_dir=tmp_path,
        work_dir=tmp_path / "work",
    )
    assert result.status == "disabled"
    assert result.png_path is None


def test_texturing_without_dense_workspace(tmp_path: Path) -> None:
    result = run_texturing(
        binary=Path("colmap.exe"),
        runner=None,
        dense_dir=None,
        mesh_path=tmp_path / "mesh.ply",
        cfg={"enabled": True},
        out_dir=tmp_path,
        work_dir=tmp_path / "work",
    )
    assert result.status.startswith("skipped")
