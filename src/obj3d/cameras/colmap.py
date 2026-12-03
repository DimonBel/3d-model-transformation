"""Run COLMAP's sparse pipeline through the pycolmap 4.2.1 bindings.

Feature extraction, matching and mapping happen on the **original** images (ARCHITECTURE.md §2
row 6): object masks are not used by default, because camera geometry must not depend on the
segmentation. Options are applied defensively — every option object in pycolmap changes between
releases, so ``_apply`` only sets attributes that exist and records what was applied.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import EnvironmentProblem, StageError

DATABASE_NAME = "database.db"


@dataclass(slots=True)
class ColmapResult:
    reconstruction: Any
    timings: dict[str, float]
    applied: dict[str, Any] = field(default_factory=dict)
    database_path: Path | None = None
    sparse_dir: Path | None = None
    device: str = "cpu"
    warnings: list[str] = field(default_factory=list)


def require_pycolmap():
    try:
        import pycolmap  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - dependency tier
        raise EnvironmentProblem(
            "pycolmap is not installed; `pip install .[sfm]` (pycolmap==4.2.1)"
        ) from exc
    return pycolmap


def colmap_version() -> str | None:
    try:
        import pycolmap

        return str(getattr(pycolmap, "__version__", "")) or None
    except Exception:  # pragma: no cover
        return None


def _apply(obj: Any, values: dict[str, Any], applied: dict[str, Any]) -> list[str]:
    """Set only the attributes that exist on this pycolmap build; return skipped keys."""
    skipped: list[str] = []
    for key, value in values.items():
        if value is None:
            continue
        if not hasattr(obj, key):
            skipped.append(key)
            continue
        try:
            setattr(obj, key, value)
            applied[key] = value
        except Exception:  # pragma: no cover - type mismatch in a future release
            skipped.append(key)
    return skipped


def focal_value(manifest_row: dict[str, Any] | None) -> float | None:
    """EXIF focal length in a model-invariant unit, or ``None`` when absent.

    ``focal_length_35mm`` is lens-equivalent and preferred; a physical ``focal_length_mm`` is next;
    the pixel prior (``focal_prior_px``) is the last resort. Two zoom settings differ here even
    when ``(make, model)`` and image size are identical (review F7).
    """
    exif = (manifest_row or {}).get("exif") or {}
    for key in ("focal_length_35mm", "focal_length_mm", "focal_prior_px"):
        value = exif.get(key)
        if value is None:
            continue
        try:
            return round(float(value), 3)
        except (TypeError, ValueError):
            continue
    return None


def exif_signature(manifest_by_name: dict[str, dict[str, Any]], names: list[str]) -> set[tuple]:
    """(make, model, focal) signatures for the given views, from the ingest manifest."""
    signatures = set()
    for name in names:
        row = manifest_by_name.get(name) or {}
        exif = row.get("exif") or {}
        signatures.add((exif.get("make"), exif.get("model"), focal_value(row)))
    return signatures


class ColmapRunner:
    def __init__(
        self,
        *,
        image_dir: Path,
        workspace: Path,
        cfg: dict[str, Any],
        threads: int = 6,
        device: str = "auto",
    ) -> None:
        self.image_dir = Path(image_dir)
        self.workspace = Path(workspace)
        self.cfg = cfg
        self.threads = int(threads)
        self.device = str(device)

    # -- helpers ---------------------------------------------------------------------
    def _pycolmap_device(self, pycolmap):
        if self.device == "cuda":
            return pycolmap.Device.cuda
        if self.device == "cpu":
            return pycolmap.Device.cpu
        return pycolmap.Device.auto

    def _camera_mode(self, pycolmap, single: bool):
        return pycolmap.CameraMode.SINGLE if single else pycolmap.CameraMode.PER_IMAGE

    # -- pipeline ---------------------------------------------------------------------
    def run(self, names: list[str], *, single_camera: bool) -> ColmapResult:
        pycolmap = require_pycolmap()
        self.workspace.mkdir(parents=True, exist_ok=True)
        database = self.workspace / DATABASE_NAME
        if database.exists():
            database.unlink()
        sparse_dir = self.workspace / "sparse"
        if sparse_dir.exists():
            shutil.rmtree(sparse_dir)
        sparse_dir.mkdir(parents=True)

        feature_cfg = dict(self.cfg.get("feature") or {})
        applied: dict[str, Any] = {}
        timings: dict[str, float] = {}
        warnings: list[str] = []

        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = str(self.cfg.get("camera_model", "OPENCV"))
        applied["camera_model"] = reader.camera_model

        extraction = pycolmap.FeatureExtractionOptions()
        skipped = _apply(
            extraction,
            {
                "max_image_size": int(feature_cfg.get("max_image_size", 2000)),
                "use_gpu": bool(feature_cfg.get("use_gpu", True)),
                "num_threads": self.threads,
            },
            applied,
        )
        if skipped:
            warnings.append(f"COLMAP feature options not present in this build: {skipped}")
        if hasattr(extraction, "sift") and feature_cfg.get("max_num_features"):
            _apply(extraction.sift, {"max_num_features": int(feature_cfg["max_num_features"])}, applied)

        started = time.perf_counter()
        pycolmap.extract_features(
            database,
            self.image_dir,
            image_names=names,
            camera_mode=self._camera_mode(pycolmap, single_camera),
            reader_options=reader,
            extraction_options=extraction,
            device=self._pycolmap_device(pycolmap),
        )
        timings["features_s"] = round(time.perf_counter() - started, 2)

        matching = pycolmap.FeatureMatchingOptions()
        _apply(
            matching,
            {
                "use_gpu": bool(feature_cfg.get("use_gpu", True)),
                "guided_matching": bool(self.cfg.get("guided_matching", True)),
                "max_num_matches": int(self.cfg.get("max_num_matches", 32768)),
                "num_threads": self.threads,
            },
            applied,
        )
        matcher = str(self.cfg.get("matcher", "exhaustive"))
        started = time.perf_counter()
        if matcher == "sequential":
            pairing = pycolmap.SequentialPairingOptions()
            _apply(
                pairing,
                {
                    "overlap": int(self.cfg.get("sequential_overlap", 10)),
                    "quadratic_overlap": bool(self.cfg.get("quadratic_overlap", True)),
                },
                applied,
            )
            if bool(self.cfg.get("loop_detection", False)):
                vocab = self.cfg.get("vocab_tree_path")
                if vocab and Path(str(vocab)).is_file():
                    _apply(
                        pairing,
                        {
                            "loop_detection": True,
                            "loop_detection_period": int(self.cfg.get("loop_detection_period", 10)),
                            "vocab_tree_path": str(vocab),
                        },
                        applied,
                    )
                else:
                    warnings.append(
                        "loop_detection requested but no vocab_tree_path file exists; sequential "
                        "matching runs without loop closure (quadratic_overlap still enabled). "
                        "Long-range loop pairs are therefore not matched."
                    )
            pycolmap.match_sequential(
                database, matching_options=matching, pairing_options=pairing,
                device=self._pycolmap_device(pycolmap),
            )
        elif matcher == "exhaustive":
            pycolmap.match_exhaustive(
                database, matching_options=matching, device=self._pycolmap_device(pycolmap)
            )
        else:
            raise StageError(f"unknown matcher {matcher!r} (exhaustive|sequential)")
        timings["matching_s"] = round(time.perf_counter() - started, 2)

        mapper_cfg = dict(self.cfg.get("mapper") or {})
        options = pycolmap.IncrementalPipelineOptions()
        _apply(
            options,
            {
                "min_num_matches": int(mapper_cfg.get("min_num_matches", 15)),
                "ba_refine_focal_length": bool(mapper_cfg.get("ba_refine_focal_length", True)),
                "ba_refine_principal_point": bool(mapper_cfg.get("ba_refine_principal_point", False)),
                "ba_refine_extra_params": bool(mapper_cfg.get("ba_refine_extra_params", False)),
                "multiple_models": bool(mapper_cfg.get("multiple_models", False)),
                "num_threads": self.threads,
            },
            applied,
        )
        started = time.perf_counter()
        reconstructions = pycolmap.incremental_mapping(
            database, self.image_dir, sparse_dir, options=options
        )
        timings["mapping_s"] = round(time.perf_counter() - started, 2)

        if not reconstructions:
            raise StageError(
                "COLMAP produced no reconstruction",
                detail=f"{len(names)} images, matcher={matcher}, see {self.workspace / 'logs'}",
            )
        reconstruction = max(reconstructions.values(), key=lambda r: r.num_reg_images())
        if len(reconstructions) > 1:
            warnings.append(
                f"COLMAP produced {len(reconstructions)} disconnected models; using the largest "
                f"({reconstruction.num_reg_images()} images)"
            )
        return ColmapResult(
            reconstruction=reconstruction,
            timings=timings,
            applied=applied,
            database_path=database,
            sparse_dir=sparse_dir,
            device=self.device,
            warnings=warnings,
        )
