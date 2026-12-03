"""Crop-level local feature verification (ORB by default, SIFT optional).

Appearance embeddings answer "does it look like the same kind of thing"; local matches answer
"do the *same* image structures survive a viewpoint change". Both are needed: two identical vans
pass either test alone (only 3D tracks separate them, which is the 1c recheck).
"""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 2:
        return rgb
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _detector(method: str, nfeatures: int):
    method = method.lower()
    if method == "sift":
        return cv2.SIFT_create(nfeatures=nfeatures) if hasattr(cv2, "SIFT_create") else None
    if method == "orb":
        return cv2.ORB_create(nfeatures=nfeatures)
    raise ValueError(f"unknown local feature method {method!r}")


def _normalise_scale(gray: np.ndarray, long_side: int) -> np.ndarray:
    """Resize so the long side is ``long_side`` (no-op when already close).

    Without this, a crop where the object is 200 px wide yields far fewer keypoints than one where
    it is 800 px wide, and the same object fails local verification in the distant views — which is
    exactly what happened on the Ignatius set (inliers 4-24 vs 96-201, same statue).
    """
    height, width = gray.shape[:2]
    current = max(height, width)
    if current <= 0 or abs(current - long_side) <= 2:
        return gray
    scale = long_side / float(current)
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=interpolation)


def match_crops(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    *,
    method: str = "orb",
    nfeatures: int = 1000,
    ratio: float = 0.75,
    ransac_px: float = 5.0,
    min_matches: int = 6,
    long_side: int = 512,
) -> dict:
    """Return ``{matches, inliers, method, homography_ok}`` for two RGB crops."""
    detector = _detector(method, nfeatures)
    if detector is None:  # pragma: no cover - SIFT absent in some OpenCV builds
        return {"matches": 0, "inliers": 0, "method": method, "homography_ok": False,
                "error": "detector unavailable"}
    gray_a = _normalise_scale(to_gray(crop_a), long_side)
    gray_b = _normalise_scale(to_gray(crop_b), long_side)
    kp_a, desc_a = detector.detectAndCompute(gray_a, None)
    kp_b, desc_b = detector.detectAndCompute(gray_b, None)
    if desc_a is None or desc_b is None or len(kp_a) < 2 or len(kp_b) < 2:
        return {"matches": 0, "inliers": 0, "method": method, "homography_ok": False}

    norm = cv2.NORM_HAMMING if method.lower() == "orb" else cv2.NORM_L2
    matcher = cv2.BFMatcher(norm)
    knn = matcher.knnMatch(desc_a, desc_b, k=2)
    good = [m for pair in knn if len(pair) == 2 for m in [pair[0]] if m.distance < ratio * pair[1].distance]
    if len(good) < min_matches:
        return {"matches": len(good), "inliers": 0, "method": method, "homography_ok": False}

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    inliers = 0
    homography_ok = False
    if len(good) >= 4:
        homography, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, ransac_px)
        if homography is not None and mask is not None:
            inliers = int(mask.sum())
            homography_ok = inliers >= 4
    return {
        "matches": len(good),
        "inliers": inliers,
        "method": method,
        "homography_ok": homography_ok,
    }


def local_score(result: dict, *, min_inliers: int) -> float:
    """Map inlier count to [0,1] for logging; the gate uses the raw count."""
    if min_inliers <= 0:
        return 1.0
    return float(min(1.0, result.get("inliers", 0) / (2.0 * min_inliers)))
