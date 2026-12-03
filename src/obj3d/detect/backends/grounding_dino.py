"""Grounding DINO (tiny) open-vocabulary detector.

Contract: boxes are returned in the **detector image space** (the resized image actually fed to
the model). The stage rescales them to original pixels via ``obj3d.detect.boxes.rescale_boxes`` —
this module never guesses the original size.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ...errors import EnvironmentProblem
from ...inference import require_local_model, torch_peak_mb, torch_peak_reset
from ...io.images import load_rgb

MODEL_KEY = "grounding-dino-tiny"
REPO_ID = "IDEA-Research/grounding-dino-tiny"


def normalise_prompt(text: str) -> str:
    """Grounding DINO expects lowercase phrases, period separated."""
    cleaned = " ".join(text.strip().lower().split())
    if not cleaned:
        raise ValueError("empty detection prompt")
    if not cleaned.endswith("."):
        cleaned += "."
    return cleaned


class GroundingDinoDetector:
    name = "grounding_dino"
    version = "transformers"

    def __init__(
        self,
        *,
        model_id: str = REPO_ID,
        device: str = "cpu",
        max_image_size: int = 1024,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        weights_key: str = MODEL_KEY,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.max_image_size = int(max_image_size)
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.weights_key = weights_key
        self._processor = None
        self._model = None
        self.load_s = 0.0
        self.params_m = None

    # -- lifecycle -------------------------------------------------------------------
    def load(self) -> "GroundingDinoDetector":
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        source = require_local_model(self.weights_key, self.model_id)
        started = time.perf_counter()
        self._processor = AutoProcessor.from_pretrained(source)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(source, dtype=torch.float32)
        self._model.to(self.device)
        self._model.eval()
        self.load_s = round(time.perf_counter() - started, 2)
        self.params_m = round(sum(p.numel() for p in self._model.parameters()) / 1e6, 2)
        torch_peak_reset()
        return self

    def close(self) -> None:
        self._model = None
        self._processor = None
        from ...inference import free_gpu

        free_gpu()

    # -- inference -------------------------------------------------------------------
    def detect(self, image_path: Path, prompt: str) -> dict:
        """Run the detector on one image.

        Returns ``{"boxes": [[x0,y0,x1,y1] in det space], "scores": [...], "labels": [...],
        "det_size": (w, h), "orig_size": (w, h), "torch_peak_mb": float|None}``.
        """
        if self._model is None or self._processor is None:
            raise RuntimeError("detector used before load()")
        import torch
        from PIL import Image

        rgb = load_rgb(image_path)  # EXIF-oriented, original pixels
        height, width = rgb.shape[:2]
        scale = self.max_image_size / float(max(width, height))
        if scale < 1.0:
            det_w = max(32, int(round(width * scale / 32)) * 32)
            det_h = max(32, int(round(height * scale / 32)) * 32)
        else:
            det_w, det_h = width, height
        image = Image.fromarray(rgb).resize((det_w, det_h), Image.BILINEAR)

        text = normalise_prompt(prompt)
        inputs = self._processor(images=image, text=text, return_tensors="pt")
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        result = self._processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(det_h, det_w)],  # det space; the stage rescales
        )[0]

        boxes = [[float(v) for v in box] for box in result.get("boxes", [])]
        scores = [float(v) for v in result.get("scores", [])]
        # transformers >=4.51 returns integer ids in "labels"; "text_labels" keeps the strings
        raw_labels = result.get("text_labels")
        if raw_labels is None:
            raw_labels = result.get("labels", [])
        labels = [str(v) for v in raw_labels]
        if not boxes:  # some versions return tensors without .tolist ordering guarantees
            raise EnvironmentProblem("detector returned no boxes structure")
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "det_size": (det_w, det_h),
            "orig_size": (width, height),
            "torch_peak_mb": torch_peak_mb(),
            "prompt": text,
            "model_id": self.model_id,
            "device": self.device,
        }


def describe() -> dict[str, str]:
    return {"name": "grounding_dino", "model": REPO_ID, "weights_key": MODEL_KEY}


def available_boxes(result: dict) -> int:
    return len(result.get("boxes") or []) if result else 0


def boxes_array(result: dict) -> np.ndarray:  # pragma: no cover - convenience
    return np.asarray(result.get("boxes") or [], dtype=np.float64)
