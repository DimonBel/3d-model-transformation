"""Stage 1 — dataset ingestion.

Validates images, applies the EXIF orientation rule, reads focal priors, groups pHash
duplicates, scores blur/exposure and writes ``output/datasets/{manifest,index}.json``.
The input folder is read-only.
"""

from __future__ import annotations

from .stage import discover_images, run

__all__ = ["discover_images", "run"]
