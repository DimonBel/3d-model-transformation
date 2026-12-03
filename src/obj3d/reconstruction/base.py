"""obj3d.reconstruction.base — the frozen reconstruction-backend contract.

Owner: developer. Frozen 2026-12-03; contract version 1.2.0.
1.1.0 = iteration-0 fix pass after review: MaskState.ABSENT, canonical-mask and
consumer-copy rules (F3/F5), ABSENT views forbidden here (F5), the result->export
mapping (F1), and up-axis ownership moved to export (F10).
1.2.0 = 2026-12-04, requested by the reconstruction specialist
(requested by the reconstruction specialist): adds
``ReconstructionInput.sparse_model_dir`` (COLMAP dense stereo cannot pick source
images or depth ranges without shared 3D tracks) and
``ReconstructionResult.auxiliary_paths`` (OBJ/MTL and similar artefacts the
runner may copy verbatim). Both are optional, so 1.1.0 backends keep working.

COORDINATE AND UNIT CONVENTIONS (normative)
-------------------------------------------
World frame: the COLMAP SfM frame unless ``ReconstructionInput.scale`` says
otherwise. It is right-handed; its origin and orientation are arbitrary unless a
gravity/scale prior was applied upstream.

Camera frame (OpenCV convention, as COLMAP uses): x right, y down, z forward.
Extrinsics are **world-to-camera** in contract v1:

    X_cam = R_wc @ X_world + t_wc          # R_wc (3,3), t_wc (3,)
    C_world = -R_wc.T @ t_wc               # camera centre in world coordinates

Projection (identical for all camera models with fx, fy, cx, cy):

    u = fx * (X_cam.x / X_cam.z) + cx
    v = fy * (X_cam.y / X_cam.z) + cy

Pixel coordinates: (0, 0) is the top-left *corner* of the top-left pixel, so the
centre of pixel (col, row) is at (col + 0.5, row + 0.5). Same convention as
COLMAP. Image size (width, height) is the ORIGINAL image size, never a resized one.

Masks (canonical form, one and only one): PNG, ``uint8``, shape
``(height, width)`` of the ORIGINAL image, **255 = the target object,
0 = everything else**, never resized, cropped or rotated. This is the only mask
representation defined by this contract.

  * A consumer that needs another pixel grid - COLMAP's undistorter, a network
    input at 1024 px, a resized dense workspace - must remap the canonical mask
    itself and write its own copy (``mask_dir`` is read-only for backends).
  * Third-party consumer polarity is **per consumer and never assumed**
    (``--ImageReader.mask_path`` for feature extraction vs
    ``--StereoFusion.mask_path`` for dense fusion may differ, including whether
    non-zero means keep or drop). It is established against the installed build
    and recorded, not guessed.
  * Dilate/erode is the caller's job. Every remap/resize is recorded in
    ``ReconstructionResult.metadata['mask_undistort']`` as
    ``{method, source, size, polarity_verified}`` and, for other resizes, in
    ``metadata['internal_resize']``.

Length unit: metres when ``scale is ScaleStatus.METRIC`` (then
``metres_per_unit == 1.0``). ``ESTIMATED`` means metric after a prior, in which
case ``metres_per_unit`` converts world units to metres. ``UNSCALED`` means the
numbers are SfM-arbitrary; backends must still be self-consistent.

Orientation: the world frame has **no known up direction**. A backend must not
re-orient, rotate to +Y, or "fix" gravity. ``export`` estimates up from the
sparse cloud and applies it only above a confidence threshold (ADR-004, F10).
A backend may resize images internally, provided the mapping is recorded in
``ReconstructionResult.metadata['internal_resize']``.

Sparse model (contract 1.2.0): ``sparse_model_dir`` points at the COLMAP sparse
model produced by the cameras stage (``cameras.bin``/``images.bin``/
``points3D.bin`` or the ``.txt`` equivalents). It is **read-only**. It exists
because COLMAP's dense stereo needs shared 3D tracks to pick source images and
depth ranges; without it PatchMatch writes no depth maps. ``None`` means the
stage produced no sparse model, and the backend must fall back to its own seed
geometry **and say so** in ``warnings`` + ``metadata['sparse_source']`` — never
pretend it used SfM points it did not receive.

BACKEND OBLIGATIONS
-------------------
1. Read only the files referenced by the input; write only inside
   ``input.work_dir`` and to the paths reported in the result. ``image_dir``,
   ``mask_dir`` and ``sparse_model_dir`` are read-only.
2. ``input.views`` contains only CLEAN / PARTIAL / OCCLUDED views. ABSENT views
   (object not in the frame) are removed by ``preprocess`` before this contract
   and must never appear. Ignore OCCLUDED views for photometric scoring; they
   may still contribute silhouettes.
3. Never let unmasked background geometry into the result silently: if the
   backend cannot honour masks, it must say so in ``warnings`` and set
   ``metadata['masking'] = 'none'``.
4. Report every artefact it produced; missing/empty files are a contract
   violation.
5. Free GPU memory before returning.
6. Do NOT write into ``output/final/`` and do NOT pre-apply isolation. The
   result is the raw reconstruction; isolation is a separate, developer-owned
   stage (see the mapping below).

RESULT -> EXPORT MAPPING (normative, F1)
----------------------------------------
The backend never decides what is exported. The runner and the stages do:

    result.mesh_path        -> reconstructions/<backend>/mesh.ply     (PRE-isolation)
    result.point_cloud_path -> reconstructions/<backend>/points.ply   (PRE-isolation)
    isolate (enabled)       -> reconstructions/<backend>/isolated_mesh.ply
                             + pointclouds/object_points.ply
    export                  -> reads isolated_mesh.ply when
                             isolate.enabled, else mesh.ply
                             (point-only backends: isolate meshes
                             object_points.ply into isolated_mesh.ply;
                             meshing there is developer-owned, not the backend's)

``result.auxiliary_paths`` (OBJ/MTL, previews, per-command logs) are copied
verbatim by the runner so the artefacts survive, but they are **never** an export
input: only the paths above feed ``export``.

Export asserts that provenance and refuses to write ``final/`` when the resolved
geometry input is not the isolated artefact while isolation is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

CONTRACT_VERSION = "1.2.0"

Float3 = NDArray[np.float64]
Float33 = NDArray[np.float64]
"""Read-only views: backends must treat arrays as immutable."""


class ExtrinsicConvention(str, Enum):
    """Direction of the stored rigid transform."""

    WORLD_TO_CAM = "world_to_cam"
    CAM_TO_WORLD = "cam_to_world"


class ScaleStatus(str, Enum):
    """What the numbers in the world frame mean."""

    METRIC = "metric"
    ESTIMATED = "estimated"
    UNSCALED = "unscaled"


class MaskState(str, Enum):
    """Per-view usability of the object mask (F5)."""

    CLEAN = "clean"
    PARTIAL = "partial"      # object touches/exceeds the image border
    OCCLUDED = "occluded"    # a foreign surface covers part of the object
    ABSENT = "absent"        # object not in this frame; mask_path is null.
    # ABSENT views are deactivated by preprocess (drop_reason "no_mask") and must
    # never appear in ReconstructionInput.views - enforced in __post_init__ below.


@dataclass(frozen=True, slots=True)
class Intrinsics:
    """One physical camera (or one cluster of identical cameras from SfM)."""

    camera_id: int
    model: str                        # COLMAP model name, e.g. "SIMPLE_RADIAL", "PINHOLE", "OPENCV"
    width: int                        # original image width in pixels
    height: int                       # original image height in pixels
    params: tuple[float, ...]         # COLMAP parameter order for `model`
    K: Float33                        # 3x3 pinhole approximation, OpenCV convention
    distortion: tuple[float, ...] = ()  # empty when the images are already undistorted

    def __post_init__(self) -> None:
        if self.K.shape != (3, 3):
            raise ValueError(f"K must be 3x3, got {self.K.shape}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image size must be positive")

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])


@dataclass(frozen=True, slots=True)
class View:
    """One registered, object-segmented image handed to a backend."""

    view_id: int                      # 0..N-1, equals the position in ReconstructionInput.views
    image_id: int                     # COLMAP image_id
    camera_id: int
    image_name: str                   # original filename, e.g. "IMG_0042.jpg"
    image_path: Path                  # absolute path to the ORIGINAL image
    mask_path: Path                   # absolute path to masks/IMG_0042.png (canonical, 255=object)
    width: int
    height: int
    R_wc: Float33                     # world -> camera rotation
    t_wc: Float3                      # world -> camera translation
    mask_area_ratio: float = 1.0      # mask pixels / (width * height)
    mask_state: MaskState = MaskState.CLEAN
    quality: float = 1.0              # upstream view-quality score in [0, 1]

    def __post_init__(self) -> None:
        if self.R_wc.shape != (3, 3):
            raise ValueError(f"view {self.view_id}: R_wc must be 3x3, got {self.R_wc.shape}")
        if self.t_wc.shape != (3,):
            raise ValueError(f"view {self.view_id}: t_wc must be (3,), got {self.t_wc.shape}")
        if not 0.0 <= self.mask_area_ratio <= 1.0:
            raise ValueError(f"view {self.view_id}: mask_area_ratio out of range")

    @property
    def image_size(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def camera_center(self) -> Float3:
        """Camera centre in world coordinates."""
        return -self.R_wc.T @ self.t_wc

    def is_occluded(self) -> bool:
        return self.mask_state == MaskState.OCCLUDED.value


@dataclass(frozen=True, slots=True)
class DatasetMetadata:
    """Provenance the backend may quote in its own metadata."""

    dataset_name: str
    scene_dir: Path                   # data/<scene>, read-only
    manifest_path: Path               # output/datasets/manifest.json
    index_path: Path                  # output/datasets/index.json
    camera_report_path: Path          # output/cameras/report.json
    focal_priors: Mapping[str, float] = field(default_factory=dict)  # image_name -> fx in px
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReconstructionInput:
    """Everything a reconstruction backend is allowed to depend on."""

    dataset: DatasetMetadata
    image_dir: Path
    mask_dir: Path
    views: tuple[View, ...]                 # ordered by view_id, dense 0..N-1
    cameras: Mapping[int, Intrinsics]       # camera_id -> Intrinsics
    extrinsic_convention: ExtrinsicConvention
    scale: ScaleStatus
    metres_per_unit: float
    work_dir: Path                          # backend scratch, inside output/reconstructions/<backend>/
    config: Mapping[str, Any]               # resolved `reconstruction:` subtree for this backend
    sparse_model_dir: Path | None = None    # stage-5 COLMAP model (cameras/images/points3D, .bin|.txt)
    seed: int = 0
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if not self.views:
            raise ValueError("ReconstructionInput needs at least one view")
        for expected, view in enumerate(self.views):
            if view.view_id != expected:
                raise ValueError(f"views must be dense 0..N-1: expected {expected}, got {view.view_id}")
            if view.camera_id not in self.cameras:
                raise ValueError(f"view {view.view_id} references unknown camera {view.camera_id}")
            if view.mask_state == MaskState.ABSENT.value:
                raise ValueError(
                    f"view {view.view_id}: ABSENT views must be deactivated by preprocess "
                    "(drop_reason 'no_mask') and never handed to a backend (F5)"
                )
        if self.extrinsic_convention != ExtrinsicConvention.WORLD_TO_CAM.value:
            raise NotImplementedError(
                "contract v1 accepts world_to_cam extrinsics only; convert before calling a backend"
            )
        if self.scale != ScaleStatus.METRIC.value and self.metres_per_unit <= 0.0:
            raise ValueError("metres_per_unit must be positive")
        if self.scale == ScaleStatus.METRIC.value and self.metres_per_unit != 1.0:
            raise ValueError("scale=METRIC requires metres_per_unit == 1.0")
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @property
    def num_views(self) -> int:
        return len(self.views)

    def view(self, view_id: int) -> View:
        return self.views[view_id]

    def intrinsics_of(self, view: View) -> Intrinsics:
        return self.cameras[view.camera_id]

    def usable_views(self) -> tuple[View, ...]:
        """Views whose mask is not marked as occluded."""
        return tuple(v for v in self.views if not v.is_occluded())


@dataclass(slots=True)
class ReconstructionStats:
    """Stage numbers. The runner copies these into output/<backend>/stats.json."""

    runtime_s: float = 0.0
    peak_rss_mb: float | None = None
    peak_vram_mb: float | None = None
    num_points: int = 0
    num_vertices: int = 0
    num_faces: int = 0
    texture_count: int = 0
    texture_pixels: int = 0
    backend_iters: int | None = None
    extra: Mapping[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class ReconstructionResult:
    """What a backend returns. Success means at least one usable geometry artefact.

    Artefacts are PRE-isolation: the runner copies ``mesh_path`` to
    ``reconstructions/<backend>/mesh.ply`` and ``export`` never reads that file
    while isolation is enabled (see the module docstring mapping, F1).
    """

    backend: str
    backend_version: str
    success: bool
    stats: ReconstructionStats
    metadata: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    point_cloud_path: Path | None = None     # .ply or COLMAP .bin, pre-isolation
    mesh_path: Path | None = None            # .ply or .obj, pre-isolation
    texture_paths: tuple[Path, ...] = ()     # base-colour maps, same order as materials
    auxiliary_paths: tuple[Path, ...] = ()   # OBJ/MTL, previews, logs: copied, never an export input
    gaussians_path: Path | None = None       # .ply with gaussian attributes, P3 only
    cameras_path: Path | None = None         # refined model, COLMAP text/binary or .json
    contract_version: str = CONTRACT_VERSION

    def validate(self) -> None:
        """Raise ValueError on a contract violation; called by the runner."""
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError(
                f"backend {self.backend} implements contract {self.contract_version}, "
                f"runner speaks {CONTRACT_VERSION}"
            )
        artefacts = [p for p in (self.point_cloud_path, self.mesh_path, self.gaussians_path) if p]
        for path in artefacts + list(self.texture_paths) + list(self.auxiliary_paths):
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"declared artefact missing or empty: {path}")
        if self.success and not artefacts:
            raise ValueError("success=True requires a point cloud, mesh or gaussians file")
        if self.success and self.mesh_path and self.stats.num_faces <= 0:
            raise ValueError("mesh reported with 0 faces")
        for key, value in self.metrics.items():
            if value != value:  # NaN
                raise ValueError(f"metric {key} is NaN")
        for warning in self.warnings:
            if not warning.strip():
                raise ValueError("empty warning string")


class ReconstructionError(RuntimeError):
    """Backend could not produce a usable result; the stage fails with this message."""


class BackendUnavailable(ReconstructionError):
    """Missing binary, weights, GPU or optional dependency; exit code 4."""


@runtime_checkable
class ReconstructionBackend(Protocol):
    """The only interface recon-specialist implements."""

    name: ClassVar[str]
    version: ClassVar[str]
    requires_gpu: ClassVar[bool]
    consumes_masks: ClassVar[bool]

    def is_available(self) -> tuple[bool, str]:
        """(available, human-readable reason) — must not raise, must not be slow."""
        ...

    def run(self, inp: ReconstructionInput) -> ReconstructionResult:
        """Produce the result. May raise ReconstructionError/BackendUnavailable."""
        ...


_REGISTRY: dict[str, type[ReconstructionBackend]] = {}


def register_backend(cls: type[ReconstructionBackend]) -> type[ReconstructionBackend]:
    """Class decorator used by every module in reconstruction/backends/."""
    for required in ("name", "version", "requires_gpu", "consumes_masks"):
        if not hasattr(cls, required):
            raise TypeError(f"{cls.__name__} is missing class attribute {required!r}")
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"backend name {cls.name!r} already registered")
    _REGISTRY[cls.name] = cls
    return cls


def available_backends() -> dict[str, tuple[bool, str]]:
    return {name: cls().is_available() for name, cls in sorted(_REGISTRY.items())}


def get_backend(name: str, config: Mapping[str, Any] | None = None) -> ReconstructionBackend:
    if name not in _REGISTRY:
        raise BackendUnavailable(
            f"unknown reconstruction backend {name!r}; available: {sorted(_REGISTRY)}"
        )
    backend = _REGISTRY[name]()
    ok, reason = backend.is_available()
    if not ok:
        raise BackendUnavailable(f"backend {name!r} unavailable: {reason}")
    return backend
