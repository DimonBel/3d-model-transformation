"""Box-as-mask fallback segmenter.

Deliberately crude and clearly labelled (``source: "box"`` in ``masks.json``): it exists for
CPU-only boxes and for tests, never as a silent substitute for SAM 2. A box mask inflates the
object's silhouette by the detector error, so the QA fields will show ``box_ioa == 1.0`` and the
state will be ``PARTIAL`` whenever the box touches the frame.
"""

from __future__ import annotations

from pathlib import Path

from ...detect.boxes import boxes_to_mask
from ...io.images import load_rgb


class BoxSegmenter:
    name = "box"
    version = "1"

    def __init__(self) -> None:
        self.load_s = 0.0
        self.params_m = 0.0

    def load(self) -> "BoxSegmenter":
        return self

    def segment(self, image_path: Path, boxes: list[list[float]]) -> list[dict]:
        rgb = load_rgb(image_path)
        height, width = rgb.shape[:2]
        return [
            {"mask": boxes_to_mask(box, width, height), "score": 1.0}
            for box in boxes
        ]

    def close(self) -> None:
        return
