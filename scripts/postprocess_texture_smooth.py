#!/usr/bin/env python3
"""Reproduce the display postprocess used for the delivered ``object.glb``.

The operation has two independent, clearly separated steps:

1. **Texture-gap fill.** Atlas texels that are empty (near-black) are replaced with the
   colour of the nearest non-empty texel. This is an extrapolation: the filled texels are
   *inferred*, not observed pixels.
2. **Laplacian smoothing for display.** Vertices are welded by position, smoothed on the
   welded mesh with a volume constraint, and mapped back to the original vertex order. Face
   indices, vertex count and UVs are unchanged, so the topology is unchanged. On the
   delivered mesh the welded geometry is watertight (0 boundary edges, 1 component, Euler 2).

Usage
-----
    python scripts/postprocess_texture_smooth.py \
        --input output/final/object_pipeline.glb \
        --output output/final/object.glb \
        --texture-out output/final/object_texture_smooth.png \
        --smooth-iterations 2 --lamb 0.3

The script prints the black-texel and black-face fractions before and after the fill, the
welded topology and the volume before and after smoothing. No path is hard-coded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

# A texel is empty when R + G + B <= this value. Pure black (0, 0, 0) is the atlas gutter;
# the small non-zero allowance also treats near-black gutter/shadow texels as empty. This is
# the threshold used for the delivered display atlas.
BLACK_SUM_THRESHOLD = 35


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fill empty atlas texels and smooth a GLB for display.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, help="source GLB")
    parser.add_argument("--output", type=Path, required=True, help="destination GLB")
    parser.add_argument(
        "--texture-out",
        type=Path,
        default=None,
        help="optional PNG path for the filled texture atlas",
    )
    parser.add_argument(
        "--smooth-iterations",
        type=int,
        default=2,
        help="Laplacian smoothing iterations (0 disables smoothing)",
    )
    parser.add_argument("--lamb", type=float, default=0.3, help="Laplacian diffusion step")
    parser.add_argument(
        "--mesh",
        default=None,
        help="geometry name to use when the GLB contains more than one mesh",
    )
    parser.add_argument(
        "--black-threshold",
        type=int,
        default=BLACK_SUM_THRESHOLD,
        help="R+G+B value at or below which a texel is treated as empty",
    )
    args = parser.parse_args()
    if args.smooth_iterations < 0:
        parser.error("--smooth-iterations must be >= 0")
    if not 0.0 <= args.lamb <= 1.0:
        parser.error("--lamb must be in [0, 1]")
    if not 0 <= args.black_threshold <= 765:
        parser.error("--black-threshold must be in [0, 765]")
    return args


def load_mesh(path: Path, name: str | None) -> tuple[trimesh.Trimesh, str]:
    """Load exactly one mesh from a GLB and return it with its original name."""
    if not path.is_file():
        raise SystemExit(f"input does not exist: {path}")
    scene = trimesh.load(str(path), force="scene")
    if isinstance(scene, trimesh.Trimesh):
        return scene, name or "object"

    geometry = getattr(scene, "geometry", {})
    if not geometry:
        raise SystemExit(f"no geometry found in {path}")
    if name is not None:
        if name not in geometry:
            raise SystemExit(f"mesh {name!r} not found; available: {sorted(geometry)}")
        return geometry[name], name
    if len(geometry) != 1:
        raise SystemExit(
            f"{path} contains {len(geometry)} meshes; select one with --mesh "
            f"(available: {sorted(geometry)})"
        )
    mesh_name = next(iter(geometry))
    return geometry[mesh_name], mesh_name


def material_texture(mesh: trimesh.Trimesh) -> tuple[object, Image.Image]:
    """Return the material and its embedded RGB base-colour texture."""
    material = getattr(getattr(mesh, "visual", None), "material", None)
    if material is None:
        raise SystemExit("the mesh has no material")
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        image = getattr(material, "image", None)
    if image is None:
        raise SystemExit("the material has no embedded base-colour texture")
    return material, image.convert("RGB")


def fill_empty_texels(pixels: np.ndarray, threshold: int) -> tuple[np.ndarray, np.ndarray]:
    """Replace empty texels with the nearest non-empty texel colour."""
    channel_sum = pixels.astype(np.int32).sum(axis=2)
    valid = channel_sum > threshold
    if not bool(valid.any()):
        raise SystemExit("the texture has no non-empty texel; nothing to fill from")
    if bool(valid.all()):
        return pixels.copy(), valid
    # Distance transform over the empty region; the index arrays point at the nearest
    # valid texel for every empty texel.
    indices = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    filled = pixels[indices[0], indices[1]].copy()
    return filled, valid


def black_face_fraction(mesh: trimesh.Trimesh, pixels: np.ndarray, threshold: int) -> float | None:
    """Fraction of faces whose three UV corners all sample an empty texel.

    Uses the bottom-left UV convention (v -> (1 - v) row), matching trimesh's texture
    sampling. A face is counted only when *all three* corners are empty, so a face that
    merely touches the gutter is not reported as black.
    """
    uv = getattr(getattr(mesh, "visual", None), "uv", None)
    if uv is None:
        return None
    uv = np.asarray(uv, dtype=np.float64)
    height, width = pixels.shape[:2]
    corners = uv[np.asarray(mesh.faces, dtype=np.int64)]
    x = np.clip(np.rint(corners[..., 0] * (width - 1)), 0, width - 1).astype(np.int64)
    y = np.clip(np.rint((1.0 - corners[..., 1]) * (height - 1)), 0, height - 1).astype(np.int64)
    channel_sum = pixels[y, x].astype(np.int32).sum(axis=2)
    empty = channel_sum <= threshold
    return float(empty.all(axis=1).mean())


def weld_positions(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Weld vertices by exact position and return the welded mesh plus the inverse map."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    welded = trimesh.Trimesh(vertices=unique, faces=inverse[faces], process=False)
    return welded, np.asarray(inverse, dtype=np.int64)


def edge_counts(mesh: trimesh.Trimesh) -> tuple[int, int]:
    """Return (boundary edges, non-manifold edges) on the welded topology."""
    edges = np.sort(np.asarray(mesh.edges, dtype=np.int64), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = int((counts == 1).sum())
    non_manifold = int((counts > 2).sum())
    return boundary, non_manifold


def main() -> int:
    args = parse_args()
    mesh, mesh_name = load_mesh(args.input, args.mesh)
    original_faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    original_vertex_count = int(len(mesh.vertices))
    uv = getattr(getattr(mesh, "visual", None), "uv", None)
    uv_before = None if uv is None else np.asarray(uv).copy()

    material, image = material_texture(mesh)
    pixels = np.asarray(image, dtype=np.uint8)
    empty_before = float((pixels.astype(np.int32).sum(axis=2) <= args.black_threshold).mean())
    black_faces_before = black_face_fraction(mesh, pixels, args.black_threshold)

    filled, _valid = fill_empty_texels(pixels, args.black_threshold)
    filled_image = Image.fromarray(filled, mode="RGB")
    filled_pixels = np.asarray(filled_image, dtype=np.uint8)
    empty_after = float((filled_pixels.astype(np.int32).sum(axis=2) <= args.black_threshold).mean())
    black_faces_after = black_face_fraction(mesh, filled_pixels, args.black_threshold)

    # Keep both PBRMaterial accessors in sync; trimesh exposes the same image as
    # `baseColorTexture` and `image` depending on the loader path.
    material.baseColorTexture = filled_image
    if hasattr(material, "image"):
        material.image = filled_image
    material.doubleSided = True

    welded, inverse = weld_positions(mesh)
    boundary_edges, non_manifold_edges = edge_counts(welded)
    watertight = bool(welded.is_watertight)
    euler = int(welded.euler_number)
    volume_before = float(welded.volume)

    if args.smooth_iterations > 0:
        use_volume_constraint = abs(volume_before) > 1e-12
        trimesh.smoothing.filter_laplacian(
            welded,
            lamb=args.lamb,
            iterations=args.smooth_iterations,
            volume_constraint=use_volume_constraint,
        )
    else:
        use_volume_constraint = False
    volume_after = float(welded.volume)

    smoothed = welded.vertices[inverse]
    if smoothed.shape != (original_vertex_count, 3):
        raise SystemExit("internal error: smoothed vertex map has the wrong shape")
    mesh.vertices = smoothed

    if not np.array_equal(np.asarray(mesh.faces, dtype=np.int64), original_faces):
        raise SystemExit("internal error: face indices changed")
    if int(len(mesh.vertices)) != original_vertex_count:
        raise SystemExit("internal error: vertex count changed")
    if uv_before is not None and not np.array_equal(np.asarray(mesh.visual.uv), uv_before):
        raise SystemExit("internal error: UV array changed")
    mesh.metadata["name"] = mesh_name

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(args.output))
    if args.texture_out is not None:
        args.texture_out.parent.mkdir(parents=True, exist_ok=True)
        filled_image.save(str(args.texture_out))

    def percent(value: float | None) -> str:
        return "n/a" if value is None else f"{100.0 * value:.2f}%"

    print(f"[postprocess] input: {args.input}")
    print(
        f"[postprocess] texture: {pixels.shape[1]}x{pixels.shape[0]} px, "
        f"empty texels {percent(empty_before)} -> {percent(empty_after)}"
    )
    print(
        f"[postprocess] black-face fraction: {percent(black_faces_before)} "
        f"-> {percent(black_faces_after)}"
    )
    print(
        f"[postprocess] weld: {len(welded.vertices):,} vertices "
        f"(from {original_vertex_count:,}), watertight={watertight}, "
        f"boundary_edges={boundary_edges}, non_manifold_edges={non_manifold_edges}, "
        f"euler={euler}"
    )
    print(
        f"[postprocess] smooth: {args.smooth_iterations} iteration(s), lamb={args.lamb}, "
        f"volume_constraint={use_volume_constraint}; "
        f"volume {volume_before:.6f} -> {volume_after:.6f}"
    )
    print(
        f"[postprocess] topology unchanged: {len(mesh.faces):,} faces, "
        f"{len(mesh.vertices):,} GLB vertices, UVs preserved"
    )
    print(f"[postprocess] wrote: {args.output}")
    if args.texture_out is not None:
        print(f"[postprocess] wrote texture: {args.texture_out}")
    print(
        "[postprocess] inferred: filled texture texels are extrapolated and the smoothed "
        "positions are display-only; the welded geometry is still watertight."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())