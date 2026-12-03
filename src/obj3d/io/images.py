"""Image decoding with a single, explicit EXIF-orientation rule.

The canonical rule (ARCHITECTURE.md §4.3): source photos are never rewritten. Every consumer
loads pixels through :func:`load_rgb`, which applies the EXIF orientation, so "the image" always
means the upright image and ``width``/``height`` in ``index.json`` match what stages see.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# EXIF tag ids we care about
TAG_ORIENTATION = 0x0112
TAG_MAKE = 0x010F
TAG_MODEL = 0x0110
TAG_FOCAL_LENGTH = 0x920A          # rational, mm
TAG_FOCAL_35MM = 0xA405            # short, mm (35 mm equivalent)
TAG_FOCAL_PLANE_X_RES = 0xA20E     # rational, pixels per unit
TAG_FOCAL_PLANE_UNIT = 0xA210      # short: 2 = inch, 3 = cm
TAG_ISO = 0x8827
TAG_EXPOSURE_TIME = 0x829A
TAG_FNUMBER = 0x829D
TAG_DATETIME_ORIGINAL = 0x9003


def exif_orientation(path: Path) -> int:
    """EXIF orientation value (1..8); 1 when absent or unreadable."""
    try:
        with Image.open(path) as im:
            value = im.getexif().get(TAG_ORIENTATION, 1)
    except Exception:  # pragma: no cover - unreadable files are handled by the caller
        return 1
    try:
        return int(value) if 1 <= int(value) <= 8 else 1
    except (TypeError, ValueError):  # pragma: no cover
        return 1


def oriented_size(path: Path) -> tuple[int, int]:
    """(width, height) of the image *after* EXIF orientation."""
    with Image.open(path) as im:
        width, height = im.size
    if exif_orientation(path) in (5, 6, 7, 8):
        return height, width
    return width, height


def load_rgb(path: Path, *, apply_exif: bool = True) -> np.ndarray:
    """Decode to uint8 RGB (H, W, 3), upright, no alpha."""
    with Image.open(path) as im:
        im.load()
        if apply_exif:
            im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def load_gray_small(path: Path, long_side: int, *, apply_exif: bool = True) -> np.ndarray:
    """Grayscale uint8 preview with the long side == ``long_side`` (aspect preserved)."""
    with Image.open(path) as im:
        im.load()
        if apply_exif:
            im = ImageOps.exif_transpose(im)
        im = im.convert("L")
        w, h = im.size
        scale = long_side / float(max(w, h))
        if scale < 1.0:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def _rational(value: object) -> float | None:
    """PIL returns IFDRational; be tolerant of tuples/None."""
    if value is None:
        return None
    try:
        num, den = value.numerator, value.denominator  # type: ignore[attr-defined]
        if den == 0:
            return None
        return float(num) / float(den)
    except AttributeError:
        try:
            return float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None


def exif_summary(path: Path, *, width: int | None = None) -> dict[str, object]:
    """The EXIF fields we keep, plus a focal-length prior in pixels when derivable.

    ``focal_prior_px`` uses the 35 mm-equivalent focal length and a 36 mm full-frame width,
    which is an approximation: it is recorded as a *prior* and later bundle adjustment is free
    to override it.
    """
    out: dict[str, object] = {"orientation": 1}
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            raw_w, raw_h = im.size
    except Exception:
        return out

    out["orientation"] = int(exif.get(TAG_ORIENTATION, 1) or 1)
    make = exif.get(TAG_MAKE)
    model = exif.get(TAG_MODEL)
    if make:
        out["make"] = str(make).strip()
    if model:
        out["model"] = str(model).strip()
    taken = exif.get(TAG_DATETIME_ORIGINAL)
    if taken:
        out["datetime_original"] = str(taken).strip()
    iso = exif.get(TAG_ISO)
    if iso:
        out["iso"] = int(iso)
    exposure = _rational(exif.get(TAG_EXPOSURE_TIME))
    if exposure:
        out["exposure_time_s"] = exposure
    fnumber = _rational(exif.get(TAG_FNUMBER))
    if fnumber:
        out["f_number"] = fnumber
    focal_mm = _rational(exif.get(TAG_FOCAL_LENGTH))
    if focal_mm:
        out["focal_length_mm"] = focal_mm
    focal35 = _rational(exif.get(TAG_FOCAL_35MM))
    if focal35:
        out["focal_length_35mm"] = focal35

    # Image width used for the pixel focal prior: the oriented width.
    px_w = width
    if px_w is None:
        px_w = raw_h if out["orientation"] in (5, 6, 7, 8) else raw_w
    prior: float | None = None
    if focal35:
        prior = float(px_w) * float(focal35) / 36.0
    elif focal_mm:
        xres = _rational(exif.get(TAG_FOCAL_PLANE_X_RES))
        unit = exif.get(TAG_FOCAL_PLANE_UNIT)
        if xres and unit in (2, 3):
            sensor_mm = (float(raw_w) / xres) * (25.4 if unit == 2 else 10.0)
            if sensor_mm > 0:
                prior = float(px_w) * float(focal_mm) / sensor_mm
    if prior and 0.2 * px_w < prior < 20.0 * px_w:
        out["focal_prior_px"] = round(prior, 2)
    return out
