"""Manual detector: the user supplies the seed box (``--select image.jpg:x0,y0,x1,y1``).

Exists so the pipeline works without any model weights — the honest fallback when the
open-vocabulary detector misses the object (task 1b smoke procedure).
"""

from __future__ import annotations

from pathlib import Path


class ManualDetector:
    name = "manual"
    version = "1"

    def __init__(self) -> None:
        self.box: list[float] | None = None
        self.image_name: str | None = None
        self.load_s = 0.0
        self.params_m = 0.0

    def load(self) -> "ManualDetector":
        return self

    def set_seed(self, image_name: str, box: list[float]) -> None:
        self.image_name = image_name
        self.box = [float(v) for v in box]

    def detect(self, image_path: Path, prompt: str) -> dict:
        from ...io.images import load_rgb

        if self.box is None:
            raise RuntimeError("ManualDetector needs set_seed() before detect()")
        rgb = load_rgb(image_path)
        height, width = rgb.shape[:2]
        is_seed = Path(image_path).name == self.image_name
        return {
            "boxes": [list(self.box)] if is_seed else [],
            "scores": [1.0] if is_seed else [],
            "labels": ["manual"] if is_seed else [],
            "det_size": (width, height),
            "orig_size": (width, height),
            "torch_peak_mb": None,
            "prompt": prompt,
            "model_id": "manual",
            "device": "cpu",
        }

    def close(self) -> None:
        return
