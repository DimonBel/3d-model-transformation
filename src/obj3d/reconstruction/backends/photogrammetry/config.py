"""Resolution and validation of the photogrammetry backend configuration.

The backend owns ``configs/reconstruction/photogrammetry.yaml``. The runner hands
``ReconstructionInput.config`` (the resolved ``reconstruction:`` subtree), which is
deep-merged over the backend defaults. ``preset: 4gb_safe`` then clamps the result
to values that fit a 4 GB GTX 1650 SUPER; every clamp is recorded so a benchmark
can see what actually ran.

Nothing here touches the filesystem except reading the backend YAML.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from obj3d.config import deep_merge
from obj3d.errors import ConfigError

_REPO_ROOT = Path(__file__).resolve().parents[5]
BACKEND_CONFIG_PATH = _REPO_ROOT / "configs" / "reconstruction" / "photogrammetry.yaml"

# The 4 GB preset is deliberately a hard clamp, not a suggestion: the default
# ``configs/default.yaml`` shipped with geom_consistency=true / num_samples=15,
# which doubles dense compute and raises peak VRAM. The clamp is recorded in
# ``metadata['preset_overrides']`` so the deviation is visible, never silent.
_VRAM_4GB_SAFE = {
    "dense.max_image_size": 1600,
    "dense.geom_consistency": False,
    "dense.num_samples": 5,
    "dense.fusion.check_num_images": 40,
    "mesh.poisson_depth": 9,
}


@dataclass(slots=True)
class ResolvedConfig:
    """Validated backend config plus provenance of every clamp."""

    data: dict[str, Any]
    preset: str
    overrides: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"photogrammetry backend config not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - only on a corrupted repo file
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def _as_int(path: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path} must be an integer, got {value!r}")
    if not lo <= value <= hi:
        raise ConfigError(f"{path} must be in [{lo}, {hi}], got {value}")
    return value


def _as_float(path: str, value: Any, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path} must be a number, got {value!r}")
    value = float(value)
    if not lo <= value <= hi:
        raise ConfigError(f"{path} must be in [{lo}, {hi}], got {value}")
    return value


def _apply_preset(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Clamp a 4 GB-safe run; return the list of (key, requested, applied) changes."""
    changes: list[dict[str, Any]] = []

    def clamp(path: str, applied: Any) -> None:
        parts = path.split(".")
        node: Any = data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        requested = node.get(parts[-1])
        if requested != applied:
            node[parts[-1]] = applied
            changes.append({"key": path, "requested": requested, "applied": applied})

    clamp("dense.max_image_size", min(int(data["dense"]["max_image_size"]), 1600))
    clamp("dense.geom_consistency", False)
    clamp("dense.num_samples", min(int(data["dense"]["num_samples"]), 5))
    clamp(
        "dense.fusion.check_num_images",
        min(int(data["dense"]["fusion"]["check_num_images"]), 40),
    )
    clamp("mesh.poisson_depth", min(int(data["mesh"]["poisson_depth"]), 9))
    return changes


def resolve_config(input_config: Mapping[str, Any] | None) -> ResolvedConfig:
    """Deep-merge the runner config over the backend defaults and validate it."""
    defaults = _load_yaml(BACKEND_CONFIG_PATH)
    merged = deep_merge(defaults, dict(input_config or {}))
    if not isinstance(merged, dict):  # pragma: no cover - defensive
        raise ConfigError("photogrammetry config must be a mapping")

    preset = str(merged.get("preset", "custom"))
    overrides: list[dict[str, Any]] = []
    warnings: list[str] = []
    if preset == "4gb_safe":
        overrides = _apply_preset(merged)
        for item in overrides:
            warnings.append(
                "4gb_safe preset overrode {key}: requested {requested!r}, applied {applied!r}".format(
                    **item
                )
            )
    elif preset != "custom":
        raise ConfigError(
            f"unknown photogrammetry preset {preset!r} (supported: 4gb_safe, custom)"
        )

    dense = merged.get("dense")
    mesh = merged.get("mesh")
    texture = merged.get("texture")
    masks = merged.get("masks")
    sparse = merged.get("sparse")
    if not all(isinstance(v, dict) for v in (dense, mesh, texture, masks, sparse)):
        raise ConfigError(
            "photogrammetry config requires dense/mesh/texture/masks/sparse mappings"
        )

    _as_int("dense.max_image_size", dense["max_image_size"], 320, 4000)
    _as_int("dense.num_samples", dense["num_samples"], 1, 64)
    _as_int("dense.window_radius", dense["window_radius"], 1, 15)
    _as_int("dense.num_iterations", dense["num_iterations"], 1, 20)
    _as_float("dense.sigma_color", dense["sigma_color"], 0.01, 1.0)
    _as_int("dense.cache_size", dense["cache_size"], 1, 256)
    _as_int("dense.fusion.min_num_pixels", dense["fusion"]["min_num_pixels"], 1, 100)
    _as_int("dense.fusion.max_num_pixels", dense["fusion"]["max_num_pixels"], 1, 100000)
    _as_int("dense.fusion.check_num_images", dense["fusion"]["check_num_images"], 1, 200)
    if dense["fusion"]["min_num_pixels"] > dense["fusion"]["max_num_pixels"]:
        raise ConfigError("dense.fusion.min_num_pixels must be <= max_num_pixels")
    _as_int("mesh.poisson_depth", mesh["poisson_depth"], 4, 14)
    _as_float("mesh.poisson_trim", mesh["poisson_trim"], 0.0, 100.0)
    _as_int("masks.dilate_px", masks["dilate_px"], 0, 20)
    _as_int("masks.threshold", masks["threshold"], 1, 254)
    _as_float("masks.max_area_ratio", masks["max_area_ratio"], 0.5, 1.0)

    input_validation = sparse.get("input_validation", {})
    if not isinstance(input_validation, dict):
        raise ConfigError("sparse.input_validation must be a mapping")
    if not isinstance(input_validation.get("check_poses", True), bool):
        raise ConfigError("sparse.input_validation.check_poses must be a boolean")
    _as_float(
        "sparse.input_validation.rotation_tolerance_deg",
        input_validation.get("rotation_tolerance_deg", 0.06),
        0.0,
        90.0,
    )
    _as_float(
        "sparse.input_validation.translation_tolerance_rel",
        input_validation.get("translation_tolerance_rel", 1e-3),
        0.0,
        1.0,
    )
    _as_float(
        "sparse.input_validation.intrinsic_tolerance_rel",
        input_validation.get("intrinsic_tolerance_rel", 1e-2),
        0.0,
        1.0,
    )

    if str(texture.get("output_type", "TXT")).upper() != "TXT":
        # We convert COLMAP's textured PLY to OBJ/MTL with an ASCII parser. A
        # binary PLY would need a second parser path for no benefit here.
        warnings.append("texture.output_type forced to TXT for OBJ conversion")
        texture["output_type"] = "TXT"
    if str(dense.get("source_images", "auto")) not in {"auto", "model", "all", "nearest"}:
        raise ConfigError("dense.source_images must be auto|model|all|nearest")
    if str(dense.get("depth_range", "auto")) not in {"auto", "model", "global", "custom"}:
        raise ConfigError("dense.depth_range must be auto|model|global|custom")
    if str(mesh.get("method", "auto")) not in {
        "auto",
        "poisson",
        "delaunay_dense",
        "delaunay_sparse",
        "advancing_front",
    }:
        raise ConfigError(
            "mesh.method must be auto|poisson|delaunay_dense|delaunay_sparse|advancing_front"
        )

    depth_min = dense.get("depth_min")
    depth_max = dense.get("depth_max")
    if depth_min is not None or depth_max is not None:
        if depth_min is None or depth_max is None:
            raise ConfigError("dense.depth_min and depth_max must be set together")
        _as_float("dense.depth_min", depth_min, 1e-6, 1e12)
        _as_float("dense.depth_max", depth_max, 1e-6, 1e12)
        if not depth_min < depth_max:
            raise ConfigError("dense.depth_min must be < depth_max")

    return ResolvedConfig(data=merged, preset=preset, overrides=overrides, warnings=warnings)
