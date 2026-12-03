"""Mask handling for COLMAP dense fusion.

Contract facts this module encodes (ADR-005 / F3):

* The canonical mask is ``uint8`` HxW of the ORIGINAL image, **255 = object**.
  ``mask_dir`` is read-only; every consumer copy is written here.
* ``stereo_fusion`` looks up ``<image_name>.png`` in a flat ``mask_path``. It
  rescales that mask to the depth-map size with a box filter but **does not
  undistort it**, so we must.
* Polarity in the installed COLMAP 4.2.1 is **white (non-zero red) = keep,
  black = ignore** (``mvs/fusion.cc``: ``(!color || color->r == 0) ? 1 : 0``).

Undistortion method: we do not reimplement COLMAP's per-model warping. We give
``colmap image_undistorter`` a *mask-only* model (same cameras, same poses, mask
file names) so the masks receive the exact same remap and resize as the dense
images. This is "COLMAP's own remap", explicitly allowed by the contract, and it
removes a whole class of interpolation/scale bugs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from obj3d.reconstruction.base import ReconstructionError, ReconstructionInput

from .model_io import write_model


@dataclass(slots=True)
class MaskPreparation:
    directory: Path
    per_view_area_ratio: dict[int, float]
    source_area_ratio_mean: float
    undistorted_area_ratio_mean: float
    metadata: dict[str, object]
    warnings: list[str]


def read_mask(
    path: Path,
    *,
    expected: tuple[int, int] | None = None,
    threshold: int = 127,
) -> np.ndarray:
    """Read a canonical mask as ``uint8`` 0/255 of shape (H, W)."""
    path = Path(path)
    if not path.is_file():
        raise ReconstructionError(f"mask not found: {path}")
    try:
        with Image.open(path) as image:
            if image.mode not in {"L", "1", "I;16", "I", "F"}:
                image = image.convert("L")
            array = np.asarray(image)
    except OSError as exc:
        raise ReconstructionError(f"could not read mask {path}: {exc}") from exc
    if array.ndim != 2:
        raise ReconstructionError(f"mask {path} must be 2-D, got shape {array.shape}")
    if expected is not None and array.shape != (expected[1], expected[0]):
        raise ReconstructionError(
            f"mask {path} is {array.shape[1]}x{array.shape[0]}, expected "
            f"{expected[0]}x{expected[1]} (width x height of the original image)"
        )
    array = array.astype(np.uint8, copy=False)
    if array.size and array.max() <= 1:
        # 0/1 masks are sometimes produced by naive exporters. The contract is
        # 0/255; normalise instead of silently treating the object as empty.
        array = (array > 0).astype(np.uint8) * 255
    binary = (array > int(threshold)).astype(np.uint8) * 255
    return binary


def area_ratio(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask)) / float(mask.size) if mask.size else 0.0


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.dilate(mask, kernel, iterations=1)


def _write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path, format="PNG")


def prepare_undistorted_masks(
    inp: ReconstructionInput,
    *,
    work_dir: Path,
    runner,
    binary: Path,
    colmap_cfg: Mapping[str, object],
    masks_cfg: Mapping[str, object],
    max_image_size: int,
    camera_ids: Mapping[int, int],
) -> MaskPreparation:
    """Undistort canonical masks through COLMAP and write fusion consumer copies."""
    work_dir = Path(work_dir)
    mask_input = work_dir / "masks_input"
    mask_model_dir = work_dir / "masks_model"
    dense_mask_dir = work_dir / "dense_masks"
    fusion_mask_dir = work_dir / "masks_undistorted"
    for directory in (mask_input, mask_model_dir, dense_mask_dir, fusion_mask_dir):
        directory.mkdir(parents=True, exist_ok=True)

    threshold = int(masks_cfg["threshold"])
    dilate_px = int(masks_cfg["dilate_px"])
    invert = str(masks_cfg.get("polarity", "verify")).lower() == "inverted"

    mask_names: dict[int, str] = {}
    source_masks: dict[int, np.ndarray] = {}
    warnings: list[str] = []
    for view in inp.views:
        mask = read_mask(view.mask_path, expected=(view.width, view.height))
        ratio = area_ratio(mask)
        if ratio < float(masks_cfg["min_area_ratio"]):
            warnings.append(
                f"view {view.view_id} ({view.image_name}): mask area {ratio:.4%} is tiny; "
                "segmentation may have failed"
            )
        if ratio > float(masks_cfg["max_area_ratio"]):
            warnings.append(
                f"view {view.view_id} ({view.image_name}): mask area {ratio:.2%} is almost "
                "the whole frame; check mask polarity/segmentation"
            )
        name = f"mask_{view.view_id:06d}.png"
        mask_names[view.view_id] = name
        source_masks[view.view_id] = mask
        _write_mask(mask_input / name, mask)

    # Mask-only model: identical cameras/poses, mask file names, no 3D points.
    write_model(inp, mask_model_dir, points=(), image_names=mask_names, write_points=False)

    runner.run(
        [
            str(binary),
            "image_undistorter",
            "--image_path",
            str(mask_input),
            "--input_path",
            str(mask_model_dir),
            "--output_path",
            str(dense_mask_dir),
            "--output_type",
            "COLMAP",
            "--max_image_size",
            str(max_image_size),
            "--num_threads",
            str(colmap_cfg.get("threads", -1)),
        ],
        label="image_undistorter_masks",
    )

    per_view_ratio: dict[int, float] = {}
    ratios_in: list[float] = []
    ratios_out: list[float] = []
    for view in inp.views:
        produced = dense_mask_dir / "images" / mask_names[view.view_id]
        if not produced.is_file():
            raise ReconstructionError(
                f"mask undistortion did not produce {produced}; COLMAP mask consumer "
                "cannot be built"
            )
        mask = read_mask(produced, threshold=threshold)
        if invert:
            mask = 255 - mask
        if float(masks_cfg["max_area_ratio"]) < area_ratio(mask) < 0.999:
            warnings.append(
                f"view {view.view_id}: undistorted mask covers {area_ratio(mask):.2%} of the "
                "frame; polarity is probably inverted (set masks.polarity: inverted if so)"
            )
        mask = dilate_mask(mask, dilate_px)
        _write_mask(fusion_mask_dir / f"{view.image_name}.png", mask)
        per_view_ratio[view.view_id] = area_ratio(mask)
        ratios_in.append(area_ratio(source_masks[view.view_id]))
        ratios_out.append(per_view_ratio[view.view_id])

    mean_in = float(np.mean(ratios_in)) if ratios_in else 0.0
    mean_out = float(np.mean(ratios_out)) if ratios_out else 0.0
    # Area is scale-invariant under undistortion, so this only catches a wrong grid/scale. It
    # cannot detect an inverted mask (inversion preserves area), which is why ``polarity_verified``
    # is deliberately left False here: only the post-fusion point-vs-mask gate may set it.
    area_consistent = abs(mean_out - mean_in) <= max(0.05, 0.25 * mean_in)
    if not area_consistent:
        warnings.append(
            f"mask undistortion area check: source white fraction {mean_in:.3%} vs undistorted "
            f"{mean_out:.3%}; verify the mask grid"
        )

    first = read_mask(dense_mask_dir / "images" / mask_names[inp.views[0].view_id])
    metadata: dict[str, object] = {
        "method": "colmap_image_undistorter_same_model",
        "source": "canonical masks (255=object) remapped by COLMAP 4.2.1",
        "size": [int(first.shape[1]), int(first.shape[0])],
        # Set to True by the backend only after the post-fusion fused-point/mask smoke gate.
        "polarity_verified": False,
        "polarity_gate": "post-fusion fused-point smoke ratio (backend)",
        "area_consistent": bool(area_consistent),
        "polarity": "white=keep, black=ignore (verified in mvs/fusion.cc)",
        "threshold": threshold,
        "dilate_px": dilate_px,
        "inverted": invert,
        "source_area_ratio_mean": mean_in,
        "undistorted_area_ratio_mean": mean_out,
        "fusion_mask_dir": str(fusion_mask_dir),
        "consumer_naming": "<image_name>.png (flat)",
    }
    return MaskPreparation(
        directory=fusion_mask_dir,
        per_view_area_ratio=per_view_ratio,
        source_area_ratio_mean=mean_in,
        undistorted_area_ratio_mean=mean_out,
        metadata=metadata,
        warnings=warnings,
    )


def mask_smoke_gate(
    ratio: float | None,
    *,
    min_ratio: float,
    fused_ply: Path,
    fusion_mask_dir: Path | str | None,
    mask_dir: Path | str | None,
) -> dict[str, object]:
    """Hard post-fusion polarity/alignment gate.

    An inverted mask keeps its area, so only the fused points' relationship to the object masks
    reveals it. Below ``min_ratio`` this raises with every path needed to diagnose the run; a
    ``None`` ratio (the test could not run) is recorded but not treated as a pass.
    """
    if ratio is None:
        return {"passed": None, "ratio": None, "min_ratio": min_ratio}
    ratio = float(ratio)
    if ratio < float(min_ratio):
        raise ReconstructionError(
            f"mask smoke test failed: only {ratio:.1%} of fused points project inside the object "
            f"masks (< {min_ratio:.0%}); this usually means inverted mask polarity. Fused cloud: "
            f"{fused_ply}. Consumer masks: {fusion_mask_dir}. Canonical masks: {mask_dir}."
        )
    return {"passed": True, "ratio": round(ratio, 6), "min_ratio": float(min_ratio)}


def fused_points_inside_masks(
    inp: ReconstructionInput,
    points_xyz: np.ndarray,
    masks_dir: Path | None = None,
    *,
    min_views: int = 1,
    sample_limit: int = 20000,
) -> tuple[float, int]:
    """Fraction of fused points that project inside >= ``min_views`` object masks.

    With ``masks_dir=None`` the **canonical** masks (``view.mask_path``, original
    pixels, original K) are used; this is the F3 smoke test. Passing
    ``masks_dir`` uses the undistorted consumer copies, which are only valid on
    the dense pixel grid.

    A proxy for mask/camera alignment, not an accuracy metric.
    """
    points_xyz = np.asarray(points_xyz, dtype=np.float64)
    if points_xyz.size == 0:
        return 0.0, 0
    if len(points_xyz) > sample_limit:
        step = max(1, len(points_xyz) // sample_limit)
        points_xyz = points_xyz[::step]
    inside_counts = np.zeros(len(points_xyz), dtype=np.int32)
    for view in inp.views:
        mask_path = (
            Path(masks_dir) / f"{view.image_name}.png"
            if masks_dir is not None
            else Path(view.mask_path)
        )
        mask = read_mask(mask_path, expected=(view.width, view.height))
        intr = inp.intrinsics_of(view)
        cam = (view.R_wc @ points_xyz.T).T + view.t_wc
        valid = cam[:, 2] > 1e-6
        u = np.full(len(points_xyz), -1.0)
        v = np.full(len(points_xyz), -1.0)
        u[valid] = intr.fx * cam[valid, 0] / cam[valid, 2] + intr.cx
        v[valid] = intr.fy * cam[valid, 1] / cam[valid, 2] + intr.cy
        xi = np.round(u).astype(np.int64)
        yi = np.round(v).astype(np.int64)
        inside = (
            valid
            & (xi >= 0)
            & (xi < view.width)
            & (yi >= 0)
            & (yi < view.height)
        )
        if np.any(inside):
            inside[inside] &= mask[yi[inside], xi[inside]] > 127
        inside_counts += inside.astype(np.int32)
    good = int(np.count_nonzero(inside_counts >= min_views))
    return good / float(len(points_xyz)), good
