"""Segmentation backends. Heavy imports stay lazy so the box fallback works without torch."""

from __future__ import annotations

from typing import Any, Protocol


class Segmenter(Protocol):
    name: str

    def load(self) -> "Segmenter": ...

    def segment(self, image_path, boxes: list[list[float]]) -> list[dict]: ...

    def close(self) -> None: ...


def build(backend: str, cfg: dict[str, Any], *, device: str) -> Segmenter:
    if backend == "sam2":
        from .sam2 import Sam2Segmenter

        models = cfg.get("models") or {}
        return Sam2Segmenter(
            model_id=str(models.get("sam2", "facebook/sam2.1-hiera-small")),
            weights_key=str(cfg.get("weights_key", "sam2.1-hiera-small")),
            device=device,
        )
    if backend == "box":
        from .box import BoxSegmenter

        return BoxSegmenter()
    raise ValueError(f"unknown segment backend {backend!r}")


__all__ = ["Segmenter", "build"]
