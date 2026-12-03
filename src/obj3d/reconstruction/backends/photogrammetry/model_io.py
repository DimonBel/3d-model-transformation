"""COLMAP sparse-model I/O: ``ReconstructionInput`` cameras/poses <-> COLMAP text.

Why text: COLMAP 4.2.1 reads ``cameras.txt/images.txt/points3D.txt`` directly and
the files are inspectable in a failure report. The developer's camera stage may
produce binary models; :func:`ensure_text_model` converts them with
``colmap model_converter`` first.

Contract notes
--------------
* Extrinsics are **world-to-camera** (``X_cam = R_wc X_world + t_wc``), exactly
  what COLMAP calls ``cam_from_world``; ``images.txt`` stores that quaternion and
  translation with no inversion.
* Camera ``K`` is a pinhole approximation; COLMAP's model parameters stay in
  COLMAP order. The writer refuses a parameter count that does not match the
  model instead of letting COLMAP reinterpret the numbers.
* 2D observations are rebuilt from the retained 3D tracks, so every
  ``point2D_idx`` in ``points3D.txt`` points at a real 2D point in ``images.txt``
  (COLMAP aborts the whole process on a dangling index).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from obj3d.reconstruction.base import Intrinsics, ReconstructionError, ReconstructionInput

# Number of parameters per COLMAP camera model (COLMAP 4.2.1, src/colmap/sensor/models.h).
CAMERA_PARAM_COUNT: dict[str, int] = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "OPENCV_FISHEYE": 8,
    "FULL_OPENCV": 12,
    "FOV": 5,
    "SIMPLE_RADIAL_FISHEYE": 4,
    "RADIAL_FISHEYE": 5,
    "THIN_PRISM_FISHEYE": 12,
    "RAD_TAN_THIN_PRISM_FISHEYE": 12,
    "EQUIRECTANGULAR": 4,
}
SPHERICAL_MODELS = frozenset({"EQUIRECTANGULAR"})
_PINHOLE_MODELS = frozenset({"SIMPLE_PINHOLE", "PINHOLE"})
_DOUBLE_FOCAL = frozenset(
    {
        "PINHOLE",
        "OPENCV",
        "OPENCV_FISHEYE",
        "FULL_OPENCV",
        "FOV",
        "THIN_PRISM_FISHEYE",
        "RAD_TAN_THIN_PRISM_FISHEYE",
        "EQUIRECTANGULAR",
    }
)


@dataclass(frozen=True, slots=True)
class Observation:
    """One 2D observation of a 3D point, in original-image pixels."""

    image_name: str
    u: float
    v: float


@dataclass(frozen=True, slots=True)
class SparsePoint:
    """A 3D point with the images that observe it (seed or imported SfM point)."""

    point_id: int
    xyz: tuple[float, float, float]
    r: int = 128
    g: int = 128
    b: int = 128
    error: float = 0.0
    observations: tuple[Observation, ...] = ()


@dataclass(slots=True)
class ImportedSparse:
    points: list[SparsePoint] = field(default_factory=list)
    source: str = ""
    source_images: int = 0
    source_points: int = 0
    dropped_points: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def mean_track_length(self) -> float:
        if not self.points:
            return 0.0
        return sum(len(p.observations) for p in self.points) / len(self.points)


@dataclass(slots=True)
class ModelFiles:
    directory: Path
    cameras_txt: Path
    images_txt: Path
    points3d_txt: Path
    camera_id_by_view: dict[int, int]
    image_id_by_view: dict[int, int]
    points_written: int
    image_ids_remapped: bool


# ---------------------------------------------------------------------------------
# Quaternions
# ---------------------------------------------------------------------------------
def rotation_to_quaternion(R: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> Hamilton quaternion ``(w, x, y, z)`` with ``w >= 0``."""
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ReconstructionError(f"R_wc must be 3x3, got {R.shape}")
    if not np.all(np.isfinite(R)):
        raise ReconstructionError("R_wc contains non-finite values")
    ortho = np.abs(R @ R.T - np.eye(3)).max()
    det = float(np.linalg.det(R))
    if ortho > 1e-4 or abs(det - 1.0) > 1e-3:
        raise ReconstructionError(
            f"R_wc is not a rotation (orthonormality {ortho:.2e}, det {det:.6f})"
        )
    trace = float(np.trace(R))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    return w, x, y, z


def quaternion_to_rotation(q: Sequence[float]) -> np.ndarray:
    """Hamilton quaternion ``(w, x, y, z)`` -> rotation matrix."""
    w, x, y, z = (float(v) for v in q)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm == 0.0:
        raise ReconstructionError(f"invalid quaternion {q!r}")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------------
# Intrinsics
# ---------------------------------------------------------------------------------
def camera_params_from_intrinsics(intr: Intrinsics) -> tuple[str, tuple[float, ...]]:
    """Return ``(model, params)`` in COLMAP order, validating ``K`` against them."""
    model = str(intr.model).upper()
    if model not in CAMERA_PARAM_COUNT:
        raise ReconstructionError(
            f"camera {intr.camera_id}: unsupported COLMAP model {intr.model!r}; "
            f"supported: {', '.join(sorted(CAMERA_PARAM_COUNT))}"
        )
    expected = CAMERA_PARAM_COUNT[model]
    params = tuple(float(v) for v in intr.params)
    if not params:
        params = _derive_params(model, intr)
    if len(params) != expected:
        raise ReconstructionError(
            f"camera {intr.camera_id}: model {model} needs {expected} parameters, "
            f"got {len(params)}"
        )
    if not all(math.isfinite(v) for v in params):
        raise ReconstructionError(f"camera {intr.camera_id}: non-finite parameter")
    _check_pinhole_consistency(model, params, intr)
    return model, params


def _derive_params(model: str, intr: Intrinsics) -> tuple[float, ...]:
    """Build COLMAP params from ``K`` + ``distortion`` when ``params`` is empty."""
    fx, fy, cx, cy = intr.fx, intr.fy, intr.cx, intr.cy
    dist = tuple(float(v) for v in intr.distortion)
    if model == "SIMPLE_PINHOLE":
        return (fx, cx, cy)
    if model == "PINHOLE":
        return (fx, fy, cx, cy)
    if model == "SIMPLE_RADIAL":
        return (fx, cx, cy, *(dist[:1] or (0.0,)))
    if model == "RADIAL":
        return (fx, cx, cy, *(dist[:2] or (0.0, 0.0)))
    if model == "OPENCV":
        return (fx, fy, cx, cy, *(dist[:4] or (0.0, 0.0, 0.0, 0.0)))
    if model == "OPENCV_FISHEYE":
        return (fx, fy, cx, cy, *(dist[:4] or (0.0, 0.0, 0.0, 0.0)))
    if model == "FULL_OPENCV":
        return (fx, fy, cx, cy, *(dist[:8] or (0.0,) * 8))
    if model == "FOV":
        return (fx, fy, cx, cy, *(dist[:1] or (0.0,)))
    if model == "SIMPLE_RADIAL_FISHEYE":
        return (fx, cx, cy, *(dist[:1] or (0.0,)))
    if model == "RADIAL_FISHEYE":
        return (fx, cx, cy, *(dist[:2] or (0.0, 0.0)))
    if model in {"THIN_PRISM_FISHEYE", "RAD_TAN_THIN_PRISM_FISHEYE"}:
        return (fx, fy, cx, cy, *(dist[:8] or (0.0,) * 8))
    if model == "EQUIRECTANGULAR":
        return (fx, fy, cx, cy)
    raise ReconstructionError(f"cannot derive parameters for model {model}")


def _check_pinhole_consistency(
    model: str, params: tuple[float, ...], intr: Intrinsics
) -> None:
    if model in _DOUBLE_FOCAL:
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    elif len(params) >= 3:
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    else:  # pragma: no cover - guarded by the count check
        return
    scale = max(abs(intr.fx), abs(intr.fy), 1.0)
    mismatch = max(abs(fx - intr.fx), abs(fy - intr.fy), abs(cx - intr.cx), abs(cy - intr.cy))
    if mismatch > 1e-2 * scale:
        raise ReconstructionError(
            f"camera {intr.camera_id}: K does not match COLMAP model {model} parameters "
            f"(max mismatch {mismatch:.3f}px, scale {scale:.1f}px)"
        )


# ---------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------
def _resolve_ids(inp: ReconstructionInput) -> tuple[dict[int, int], dict[int, int], bool]:
    """Validate/repair camera and image ids; return (camera_ids, image_ids, remapped)."""
    camera_ids: dict[int, int] = {}
    used: set[int] = set()
    for view in inp.views:
        intr = inp.intrinsics_of(view)
        existing = camera_ids.get(intr.camera_id)
        if existing is not None and existing != intr.camera_id:
            raise ReconstructionError(f"camera id {intr.camera_id} is ambiguous")
        camera_ids[intr.camera_id] = intr.camera_id
        used.add(intr.camera_id)
    if any(cid <= 0 for cid in used):
        remap = {cid: i + 1 for i, cid in enumerate(sorted(used))}
        camera_ids = {old: remap[old] for old in camera_ids}
        used = set(remap.values())

    image_ids: dict[int, int] = {}
    seen: set[int] = set()
    remapped = False
    for view in inp.views:
        image_ids[view.view_id] = int(view.image_id)
        if view.image_id <= 0 or view.image_id in seen:
            remapped = True
        seen.add(int(view.image_id))
    if remapped:
        image_ids = {view.view_id: i + 1 for i, view in enumerate(inp.views)}

    names = [view.image_name for view in inp.views]
    if len(set(names)) != len(names):
        raise ReconstructionError(
            "ReconstructionInput contains duplicate image_name values; COLMAP "
            "identifies images by name, so the input is ambiguous"
        )
    return camera_ids, image_ids, remapped


def write_model(
    inp: ReconstructionInput,
    out_dir: Path,
    *,
    points: Sequence[SparsePoint] = (),
    image_names: Mapping[int, str] | None = None,
    write_points: bool = True,
) -> ModelFiles:
    """Write a COLMAP text model for ``inp``.

    ``image_names`` overrides the image file names (used to build the mask-only
    undistortion model); ``points`` may be imported SfM points or mask-seed points.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    camera_ids, image_ids, remapped = _resolve_ids(inp)

    cameras_txt = out_dir / "cameras.txt"
    images_txt = out_dir / "images.txt"
    points_txt = out_dir / "points3D.txt"

    # --- cameras ---------------------------------------------------------------
    by_camera: dict[int, Intrinsics] = {}
    for view in inp.views:
        intr = inp.intrinsics_of(view)
        cid = camera_ids[intr.camera_id]
        previous = by_camera.get(cid)
        if previous is not None:
            if (
                previous.model != intr.model
                or previous.params != intr.params
                or previous.width != intr.width
                or previous.height != intr.height
            ):
                raise ReconstructionError(
                    f"camera id {intr.camera_id} maps to two different intrinsics"
                )
            continue
        by_camera[cid] = intr
        if view.width != intr.width or view.height != intr.height:
            raise ReconstructionError(
                f"view {view.view_id} is {view.width}x{view.height} but its camera "
                f"{intr.camera_id} is {intr.width}x{intr.height}"
            )

    with cameras_txt.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Camera list with one line of data per camera:\n")
        handle.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        handle.write(f"# Number of cameras: {len(by_camera)}\n")
        for cid in sorted(by_camera):
            intr = by_camera[cid]
            model, params = camera_params_from_intrinsics(intr)
            values = " ".join(f"{v:.17g}" for v in params)
            handle.write(f"{cid} {model} {intr.width} {intr.height} {values}\n")

    # --- points and 2D observations -------------------------------------------
    point_lines: list[str] = []
    obs_by_image: dict[int, list[tuple[float, float, int]]] = {
        view.view_id: [] for view in inp.views
    }
    name_to_view = {
        (image_names or {}).get(view.view_id, view.image_name): view for view in inp.views
    }
    next_point_id = 1
    kept = 0
    if write_points:
        for point in points:
            observations: list[Observation] = []
            seen_images: set[str] = set()
            for obs in point.observations:
                if obs.image_name in seen_images:
                    continue
                if not (math.isfinite(obs.u) and math.isfinite(obs.v)):
                    continue
                view = name_to_view.get(obs.image_name)
                if view is None:
                    continue
                if not (
                    -0.5 * view.width <= obs.u <= 1.5 * view.width
                    and -0.5 * view.height <= obs.v <= 1.5 * view.height
                ):
                    continue
                observations.append(obs)
                seen_images.add(obs.image_name)
            if len(observations) < 2:
                continue
            pid = next_point_id
            next_point_id += 1
            for obs in observations:
                view = name_to_view[obs.image_name]
                obs_by_image[view.view_id].append((obs.u, obs.v, pid))
            track = " ".join(
                f"{image_ids[name_to_view[obs.image_name].view_id]} "
                f"{len(obs_by_image[name_to_view[obs.image_name].view_id]) - 1}"
                for obs in observations
            )
            r, g, b = (max(0, min(255, int(v))) for v in (point.r, point.g, point.b))
            error = float(point.error) if math.isfinite(point.error) else 0.0
            point_lines.append(
                f"{pid} {point.xyz[0]:.17g} {point.xyz[1]:.17g} {point.xyz[2]:.17g} "
                f"{r} {g} {b} {error:.9g} {track}"
            )
            kept += 1

    # --- images ---------------------------------------------------------------
    with images_txt.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Image list with two lines of data per image:\n")
        handle.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        handle.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        handle.write(f"# Number of images: {len(inp.views)}\n")
        for view in inp.views:
            name = (image_names or {}).get(view.view_id, view.image_name)
            qw, qx, qy, qz = rotation_to_quaternion(np.asarray(view.R_wc, dtype=np.float64))
            tx, ty, tz = (float(v) for v in view.t_wc)
            cid = camera_ids[inp.intrinsics_of(view).camera_id]
            handle.write(
                f"{image_ids[view.view_id]} {qw:.17g} {qx:.17g} {qy:.17g} {qz:.17g} "
                f"{tx:.17g} {ty:.17g} {tz:.17g} {cid} {name}\n"
            )
            tokens: list[str] = []
            for u, v, pid in obs_by_image[view.view_id]:
                tokens.append(f"{u:.17g} {v:.17g} {pid}")
            handle.write(" ".join(tokens) + "\n")

    with points_txt.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# 3D point list with one line of data per point:\n")
        handle.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        handle.write(f"# Number of points: {len(point_lines)}\n")
        for line in point_lines:
            handle.write(line + "\n")

    return ModelFiles(
        directory=out_dir,
        cameras_txt=cameras_txt,
        images_txt=images_txt,
        points3d_txt=points_txt,
        camera_id_by_view={
            view.view_id: camera_ids[inp.intrinsics_of(view).camera_id] for view in inp.views
        },
        image_id_by_view=image_ids,
        points_written=kept,
        image_ids_remapped=remapped,
    )


# ---------------------------------------------------------------------------------
# Reading an existing sparse model
# ---------------------------------------------------------------------------------
def ensure_text_model(model_dir: Path, work_dir: Path, runner) -> Path:
    """Return a directory with text model files, converting a binary model if needed."""
    model_dir = Path(model_dir)
    if all(
        (model_dir / f).is_file() for f in ("cameras.txt", "images.txt", "points3D.txt")
    ):
        return model_dir
    if not all(
        (model_dir / f).is_file() for f in ("cameras.bin", "images.bin", "points3D.bin")
    ):
        raise ReconstructionError(
            f"sparse model {model_dir} contains neither cameras/images/points3D .txt nor .bin"
        )
    text_dir = Path(work_dir) / "sparse_txt"
    text_dir.mkdir(parents=True, exist_ok=True)
    runner.run(
        [
            runner_binary(runner),
            "model_converter",
            "--input_path",
            str(model_dir),
            "--output_path",
            str(text_dir),
            "--output_type",
            "TXT",
        ],
        label="model_converter_sparse",
    )
    return text_dir


def runner_binary(runner) -> str:
    """The COLMAP binary a CommandRunner was created with, if it recorded it."""
    binary = getattr(runner, "colmap_binary", None)
    if binary:
        return str(binary)
    from .runner import require_colmap

    return str(require_colmap())


def import_sparse_model(model_dir: Path, view_names: Iterable[str]) -> ImportedSparse:
    """Read ``points3D.txt`` + ``images.txt`` and keep observations on our views."""
    model_dir = Path(model_dir)
    wanted = set(view_names)
    images_txt = model_dir / "images.txt"
    points_txt = model_dir / "points3D.txt"
    if not images_txt.is_file() or not points_txt.is_file():
        raise ReconstructionError(f"sparse model {model_dir} lacks images/points3D text")

    names: dict[int, str] = {}
    points2d: dict[int, list[tuple[float, float]]] = {}
    lines = images_txt.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) < 10:
            raise ReconstructionError(f"malformed images.txt line: {line!r}")
        image_id = int(tokens[0])
        name = tokens[9]
        names[image_id] = name
        if index >= len(lines):
            raise ReconstructionError("images.txt ends without a POINTS2D line")
        obs_tokens = lines[index].split()
        index += 1
        if len(obs_tokens) % 3 != 0:
            raise ReconstructionError(f"malformed POINTS2D line for {name!r}")
        points2d[image_id] = [
            (float(obs_tokens[3 * k]), float(obs_tokens[3 * k + 1]))
            for k in range(len(obs_tokens) // 3)
        ]

    result = ImportedSparse(source=str(model_dir), source_images=len(names))
    for line in points_txt.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) < 8:
            result.dropped_points += 1
            continue
        source_points = result.source_points
        result.source_points += 1
        point_id = int(tokens[0])
        try:
            xyz = (float(tokens[1]), float(tokens[2]), float(tokens[3]))
            rgb = (int(tokens[4]), int(tokens[5]), int(tokens[6]))
            error = float(tokens[7])
        except ValueError:
            result.dropped_points += 1
            continue
        if len(tokens[8:]) % 2 != 0:
            result.dropped_points += 1
            continue
        observations: list[Observation] = []
        seen: set[str] = set()
        for k in range(0, len(tokens[8:]), 2):
            image_id = int(tokens[8 + k])
            p2d_idx = int(tokens[9 + k])
            name = names.get(image_id)
            if name is None or name not in wanted or name in seen:
                continue
            image_points = points2d.get(image_id, [])
            if p2d_idx < 0 or p2d_idx >= len(image_points):
                continue
            u, v = image_points[p2d_idx]
            observations.append(Observation(name, u, v))
            seen.add(name)
        if len(observations) < 2:
            result.dropped_points += 1
            continue
        result.points.append(
            SparsePoint(
                point_id=point_id if point_id > 0 else source_points + 1,
                xyz=xyz,
                r=rgb[0],
                g=rgb[1],
                b=rgb[2],
                error=error,
                observations=tuple(observations),
            )
        )
    if len(result.points) < 2:
        result.warnings.append(
            f"sparse model {model_dir} contributed only {len(result.points)} usable points"
        )
    return result


# ---------------------------------------------------------------------------------
# Validating an input sparse model against ReconstructionInput views
# ---------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ModelCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: tuple[float, ...]


@dataclass(slots=True)
class ModelValidation:
    """Result of checking an input sparse model against the views it will drive."""

    registered_images: int
    matched_images: int
    extra_images: tuple[str, ...] = ()
    warnings: list[str] = field(default_factory=list)


def read_model_cameras(model_dir: Path) -> dict[int, ModelCamera]:
    """Parse ``cameras.txt`` into ``camera_id -> ModelCamera`` (COLMAP parameter order)."""
    model_dir = Path(model_dir)
    path = model_dir / "cameras.txt"
    if not path.is_file():
        raise ReconstructionError(f"sparse model {model_dir} lacks cameras.txt")
    cameras: dict[int, ModelCamera] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) < 4:
            raise ReconstructionError(f"malformed cameras.txt line: {line!r}")
        try:
            camera_id = int(tokens[0])
            model = tokens[1].upper()
            width, height = int(tokens[2]), int(tokens[3])
            params = tuple(float(v) for v in tokens[4:])
        except ValueError as exc:
            raise ReconstructionError(f"malformed cameras.txt line: {line!r}") from exc
        expected = CAMERA_PARAM_COUNT.get(model)
        if expected is None:
            raise ReconstructionError(f"camera {camera_id}: unsupported COLMAP model {model!r}")
        if len(params) != expected:
            raise ReconstructionError(
                f"camera {camera_id}: model {model} needs {expected} parameters, got {len(params)}"
            )
        if width <= 0 or height <= 0:
            raise ReconstructionError(f"camera {camera_id}: invalid size {width}x{height}")
        cameras[camera_id] = ModelCamera(camera_id, model, width, height, params)
    if not cameras:
        raise ReconstructionError(f"sparse model {model_dir} has no cameras")
    return cameras


def read_model_poses(model_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse ``images.txt`` headers into ``name -> (R_wc, t_wc, camera_id)``.

    COLMAP stores world-to-camera extrinsics, the same convention as
    :class:`~obj3d.reconstruction.base.View`, so no inversion is applied.
    """
    model_dir = Path(model_dir)
    path = model_dir / "images.txt"
    if not path.is_file():
        raise ReconstructionError(f"sparse model {model_dir} lacks images.txt")
    lines = path.read_text(encoding="utf-8").splitlines()
    poses: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) < 10:
            raise ReconstructionError(f"malformed images.txt line: {line!r}")
        try:
            qvec = tuple(float(v) for v in tokens[1:5])
            tvec = np.array([float(v) for v in tokens[5:8]], dtype=np.float64)
            camera_id = int(tokens[8])
        except ValueError as exc:
            raise ReconstructionError(f"malformed images.txt line: {line!r}") from exc
        name = tokens[9]
        if name in poses:
            raise ReconstructionError(f"duplicate image name {name!r} in images.txt")
        poses[name] = (quaternion_to_rotation(qvec), tvec, camera_id)
        if index >= len(lines):
            raise ReconstructionError(f"images.txt ends without a POINTS2D line for {name!r}")
        index += 1  # POINTS2D line; not needed for alignment checks
    if not poses:
        raise ReconstructionError(f"sparse model {model_dir} has no registered images")
    return poses


def pinhole_from_model(model: str, params: Sequence[float]) -> tuple[float, float, float, float]:
    """Return ``(fx, fy, cx, cy)`` implied by a COLMAP camera model's parameters."""
    model = model.upper()
    if model in _DOUBLE_FOCAL:
        return float(params[0]), float(params[1]), float(params[2]), float(params[3])
    return float(params[0]), float(params[0]), float(params[1]), float(params[2])


def validate_sparse_model(
    inp: ReconstructionInput,
    model_dir: Path,
    *,
    check_poses: bool = True,
    rotation_tolerance_deg: float = 0.06,
    translation_tolerance_rel: float = 1e-3,
    intrinsic_tolerance_rel: float = 1e-2,
) -> ModelValidation:
    """Check that an input sparse model describes the same views/frames as ``inp``.

    Raises :class:`ReconstructionError` on any mismatch instead of silently mixing
    an input view with a camera or pose from a different model. Extra registered
    images in the model (views filtered out by preprocess) are ignored with a
    warning; every input view must be present.
    """
    cameras = read_model_cameras(model_dir)
    poses = read_model_poses(model_dir)
    input_names = [view.image_name for view in inp.views]
    missing = [name for name in input_names if name not in poses]
    if missing:
        shown = ", ".join(repr(name) for name in missing[:5])
        model_sample = ", ".join(repr(name) for name in list(poses)[:5])
        raise ReconstructionError(
            f"sparse model is not aligned with the input views: {len(missing)} of "
            f"{len(input_names)} image name(s) missing from the model (e.g. {shown}); "
            f"model names start with {model_sample}. Image names must match exactly."
        )
    input_set = set(input_names)
    extra = tuple(name for name in poses if name not in input_set)
    validation = ModelValidation(
        registered_images=len(poses), matched_images=len(input_names), extra_images=extra
    )
    if extra:
        validation.warnings.append(
            f"sparse model has {len(extra)} registered image(s) not in the input views; ignored"
        )

    for view in inp.views:
        R_model, t_model, camera_id = poses[view.image_name]
        intr = inp.intrinsics_of(view)
        model_cam = cameras.get(camera_id)
        if model_cam is None:
            raise ReconstructionError(
                f"image {view.image_name!r} references camera {camera_id} absent from cameras.txt"
            )

        if (model_cam.width, model_cam.height) != (intr.width, intr.height):
            raise ReconstructionError(
                f"image {view.image_name!r}: sparse-model camera {camera_id} is "
                f"{model_cam.width}x{model_cam.height}, input intrinsics are "
                f"{intr.width}x{intr.height}; refusing to mix"
            )
        fx, fy, cx, cy = pinhole_from_model(model_cam.model, model_cam.params)
        scale = max(abs(intr.fx), abs(intr.fy), 1.0)
        delta = max(abs(fx - intr.fx), abs(fy - intr.fy), abs(cx - intr.cx), abs(cy - intr.cy))
        if delta > intrinsic_tolerance_rel * scale:
            raise ReconstructionError(
                f"image {view.image_name!r}: sparse-model camera {camera_id} intrinsics "
                f"mismatch (max {delta:.3f}px > {intrinsic_tolerance_rel * scale:.3f}px); "
                "refusing to mix"
            )
        if model_cam.model != str(intr.model).upper():
            validation.warnings.append(
                f"camera {camera_id}: sparse model uses {model_cam.model}, input says "
                f"{intr.model}; pinhole intrinsics match"
            )

        if not check_poses:
            continue
        R_in = np.asarray(view.R_wc, dtype=np.float64)
        t_in = np.asarray(view.t_wc, dtype=np.float64)
        relative = R_model.T @ R_in
        cos = (float(np.trace(relative)) - 1.0) / 2.0
        angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
        trans_error = float(np.linalg.norm(t_model - t_in))
        trans_scale = max(
            float(np.linalg.norm(t_in)), float(np.linalg.norm(t_model)), 1e-6
        )
        trans_tol = translation_tolerance_rel * trans_scale
        if angle_deg > rotation_tolerance_deg or trans_error > trans_tol:
            raise ReconstructionError(
                f"image {view.image_name!r}: pose mismatch between the input and the sparse "
                f"model (rotation {angle_deg:.4f} deg vs tol {rotation_tolerance_deg:.4f} deg, "
                f"translation {trans_error:.6g} vs tol {trans_tol:.6g}); refusing to mix frames"
            )
    return validation
