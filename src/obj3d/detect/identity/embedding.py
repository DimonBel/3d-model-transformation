"""DINOv2 crop embeddings for identity matching (no classification head, no fine-tuning)."""

from __future__ import annotations

import numpy as np

from ...inference import require_local_model, torch_peak_reset
from ...io.images import load_rgb

MODEL_KEY = "dinov2-small"
REPO_ID = "facebook/dinov2-small"


def crop_rgb(rgb: np.ndarray, box: list[float], *, context: float = 0.15) -> np.ndarray:
    """Crop ``box`` (original pixels) with a relative margin, clipped to the image."""
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box]
    pad_x = (x1 - x0) * context
    pad_y = (y1 - y0) * context
    x0 = int(max(0, np.floor(x0 - pad_x)))
    y0 = int(max(0, np.floor(y0 - pad_y)))
    x1 = int(min(width, np.ceil(x1 + pad_x)))
    y1 = int(min(height, np.ceil(y1 + pad_y)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError(f"degenerate crop for box {box}")
    return rgb[y0:y1, x0:x1]


class DinoEmbedder:
    name = "dinov2"
    version = "transformers"

    def __init__(
        self,
        *,
        model_id: str = REPO_ID,
        weights_key: str = MODEL_KEY,
        device: str = "cpu",
        size: int = 224,
    ) -> None:
        self.model_id = model_id
        self.weights_key = weights_key
        self.device = device
        self.size = int(size)
        self._processor = None
        self._model = None
        self.load_s = 0.0

    def load(self) -> "DinoEmbedder":
        import time

        from transformers import AutoImageProcessor, AutoModel

        source = require_local_model(self.weights_key, self.model_id)
        started = time.perf_counter()
        self._processor = AutoImageProcessor.from_pretrained(source)
        if "size" in getattr(self._processor, "size", {}):
            self._processor.size = {"height": self.size, "width": self.size}
        self._model = AutoModel.from_pretrained(source)
        self._model.to(self.device).eval()
        self.load_s = round(time.perf_counter() - started, 2)
        torch_peak_reset()
        return self

    def close(self) -> None:
        self._model = None
        self._processor = None
        from ...inference import free_gpu

        free_gpu()

    def embed(self, rgb: np.ndarray) -> np.ndarray:
        """L2-normalised CLS embedding of an RGB uint8 crop."""
        if self._model is None or self._processor is None:
            raise RuntimeError("embedder used before load()")
        import torch
        from PIL import Image

        image = Image.fromarray(rgb)
        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        if getattr(outputs, "pooler_output", None) is not None:
            vector = outputs.pooler_output[0]
        else:  # pragma: no cover - DINOv2 exposes a pooler; CLS is the fallback
            vector = outputs.last_hidden_state[0, 0]
        array = vector.detach().float().cpu().numpy()
        norm = float(np.linalg.norm(array))
        return array / norm if norm > 0 else array


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def embed_image(embedder: DinoEmbedder, path, box: list[float], *, context: float = 0.15) -> np.ndarray:
    return embedder.embed(crop_rgb(load_rgb(path), box, context=context))
