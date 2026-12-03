"""Perceptual hash for duplicate detection.

64-bit DCT pHash, implemented locally so the base tier needs no ``imagehash`` dependency.
Distance is Hamming distance on the 64-bit values: <= ``ingest.duplicate_phash_threshold``
(default 6) is treated as the same viewpoint.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.fft import dct


def phash(gray: np.ndarray, *, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Return the pHash as 16 hex chars (64 bits). ``gray`` is uint8 HxW."""
    size = hash_size * highfreq_factor
    small = np.asarray(
        Image.fromarray(gray).resize((size, size), Image.LANCZOS), dtype=np.float64
    )
    coeffs = dct(dct(small, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = coeffs[:hash_size, :hash_size].ravel()
    median = np.median(low[1:])  # drop the DC term
    bits = (low > median).astype(np.uint64)
    value = np.uint64(0)
    for bit in bits:
        value = (value << np.uint64(1)) | np.uint64(int(bit))
    return f"{int(value):016x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def group_duplicates(
    hashes: dict[str, str], threshold: int
) -> tuple[dict[str, int], dict[str, str]]:
    """Greedy grouping in the given (already sorted) order.

    Returns ``(group_of, duplicate_of)``: the group id per image name, and for a duplicate the
    name of the first image in its group. Greedy is enough because photos arrive in sorted
    order and the intent is "drop near-identical viewpoints", not a perfect clustering.
    """
    group_of: dict[str, int] = {}
    duplicate_of: dict[str, str] = {}
    representatives: list[tuple[str, str]] = []  # (name, hash)
    for name, value in hashes.items():
        match: str | None = None
        for rep_name, rep_hash in representatives:
            if hamming(value, rep_hash) <= threshold:
                match = rep_name
                break
        if match is None:
            group_id = len(representatives)
            representatives.append((name, value))
            group_of[name] = group_id
        else:
            group_of[name] = group_of[match]
            duplicate_of[name] = match
    return group_of, duplicate_of
