"""Backends for the detect stage.

Import is lazy on purpose: ``obj3d detect --select ...`` (the manual path) must work on a machine
without torch or weights, so nothing heavy is imported until a backend is actually built.
"""

from __future__ import annotations

from typing import Any, Protocol


class Detector(Protocol):
    name: str

    def load(self) -> "Detector": ...

    def detect(self, image_path, prompt: str) -> dict: ...

    def close(self) -> None: ...


def build(backend: str, cfg: dict[str, Any], *, device: str) -> Detector:
    if backend == "grounding_dino":
        from .grounding_dino import GroundingDinoDetector

        models = cfg.get("models") or {}
        return GroundingDinoDetector(
            model_id=str(models.get("grounding_dino", "IDEA-Research/grounding-dino-tiny")),
            device=device,
            max_image_size=int(cfg.get("max_image_size", 1024)),
            box_threshold=float(cfg.get("box_threshold", 0.25)),
            text_threshold=float(cfg.get("text_threshold", 0.25)),
            weights_key=str(cfg.get("weights_key", "grounding-dino-tiny")),
        )
    if backend == "manual":
        from .manual import ManualDetector

        return ManualDetector()
    raise ValueError(f"unknown detect backend {backend!r}")


__all__ = ["Detector", "build"]
