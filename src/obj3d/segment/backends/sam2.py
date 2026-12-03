"""SAM 2.1 (hiera-small) prompted segmentation via transformers.

One image at a time, boxes as prompts, masks returned in **original image pixels** by the
processor's ``post_process_masks`` (which resizes back from the 1024-px model grid).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ...inference import require_local_model, torch_peak_mb, torch_peak_reset
from ...io.images import load_rgb

MODEL_KEY = "sam2.1-hiera-small"
REPO_ID = "facebook/sam2.1-hiera-small"


class Sam2Segmenter:
    name = "sam2"
    version = "transformers"

    def __init__(
        self,
        *,
        model_id: str = REPO_ID,
        weights_key: str = MODEL_KEY,
        device: str = "cpu",
    ) -> None:
        self.model_id = model_id
        self.weights_key = weights_key
        self.device = device
        self._processor = None
        self._model = None
        self.load_s = 0.0
        self.params_m = None

    def load(self) -> "Sam2Segmenter":
        import torch
        from transformers import Sam2Model, Sam2Processor

        source = require_local_model(self.weights_key, self.model_id)
        started = time.perf_counter()
        self._processor = Sam2Processor.from_pretrained(source)
        self._model = Sam2Model.from_pretrained(source)
        self._model.to(self.device).eval()
        self.load_s = round(time.perf_counter() - started, 2)
        self.params_m = round(sum(p.numel() for p in self._model.parameters()) / 1e6, 2)
        torch_peak_reset()
        return self

    def close(self) -> None:
        self._model = None
        self._processor = None
        from ...inference import free_gpu

        free_gpu()

    def segment(self, image_path: Path, boxes: list[list[float]]) -> list[dict]:
        """Return one ``{mask: uint8 HxW (255=object), score: float}`` per input box."""
        if self._model is None or self._processor is None:
            raise RuntimeError("segmenter used before load()")
        if not boxes:
            return []
        import torch
        from PIL import Image

        rgb = load_rgb(image_path)
        height, width = rgb.shape[:2]
        inputs = self._processor(
            images=Image.fromarray(rgb),
            input_boxes=[[[float(v) for v in box] for box in boxes]],
            return_tensors="pt",
        )
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs, multimask_output=True)

        masks = self._processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            mask_threshold=0.0,
            binarize=True,
        )[0]
        scores = getattr(outputs, "iou_scores", None)
        scores_np = scores.detach().cpu().numpy() if scores is not None else None

        masks_np = masks.detach().cpu().numpy() if hasattr(masks, "detach") else np.asarray(masks)
        if scores_np is not None and scores_np.ndim == 3:
            scores_np = scores_np[0]  # drop the batch dimension: (num_boxes, num_masks)
        # shape is (num_boxes, num_masks, H, W)
        results: list[dict] = []
        for index in range(len(boxes)):
            candidates = masks_np[index]
            if candidates.ndim == 2:  # pragma: no cover - single-mask fallback
                candidates = candidates[None, ...]
            if scores_np is not None and scores_np.ndim == 2 and index < len(scores_np):
                best = int(np.argmax(scores_np[index]))
                confidence = float(scores_np[index][best])
            else:  # pragma: no cover - pick the largest mask
                areas = [int(c.sum()) for c in candidates]
                best = int(np.argmax(areas))
                confidence = 0.0
            mask = (np.asarray(candidates[best]) > 0).astype(np.uint8) * 255
            if mask.shape != (height, width):  # pragma: no cover - defensive
                import cv2

                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            results.append({"mask": mask, "score": round(confidence, 4)})
        return results


def check() -> dict:
    return {"model": REPO_ID, "weights_key": MODEL_KEY, "torch_peak_mb": torch_peak_mb()}
