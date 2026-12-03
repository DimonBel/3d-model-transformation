"""Overlap check before SfM — a declared proxy, not a geometric measurement.

Without camera poses there is no honest way to compute true view overlap, so this module uses the
64-bit pHash already computed by ``ingest`` as a *similarity proxy*:

    similarity(a, b) = 1 - hamming(a, b) / 64

and counts, per view, how many other views exceed ``similarity_min``. That is enough to catch a
view that has nothing in common with the rest of the set (an accidental extra photo), which is the
only decision it is allowed to make. It is **not** a coverage or baseline measurement.

Limits, recorded in ``viewset.json``/``preprocess.json`` so nobody mistakes it for geometry:
  * global descriptor: blind to rotation, scale and partial occlusion;
  * two views of the same wall from opposite sides can score high while sharing no object;
  * conversely, a rotated view of the same object can score low.
Therefore ``low_overlap`` is only applied with ``preprocess.overlap.enabled`` and a configurable
minimum neighbour count, and it never overrides a geometric stage's later findings.
"""

from __future__ import annotations

from collections.abc import Mapping

METHOD = "phash_hamming_proxy"


def similarity(hash_a: str, hash_b: str) -> float:
    """1.0 == identical 64-bit pHash, 0.0 == every bit differs."""
    if not hash_a or not hash_b or len(hash_a) != len(hash_b):
        return 0.0
    distance = bin(int(hash_a, 16) ^ int(hash_b, 16)).count("1")
    return 1.0 - distance / 64.0


def neighbour_counts(
    hashes: Mapping[str, str], *, similarity_min: float
) -> tuple[dict[str, int], dict[str, float]]:
    """Per view: number of other views above the threshold, and the best similarity seen."""
    names = list(hashes)
    counts: dict[str, int] = {name: 0 for name in names}
    best: dict[str, float] = {name: 0.0 for name in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            score = similarity(hashes[a], hashes[b])
            if score >= similarity_min:
                counts[a] += 1
                counts[b] += 1
            best[a] = max(best[a], score)
            best[b] = max(best[b], score)
    return counts, best
