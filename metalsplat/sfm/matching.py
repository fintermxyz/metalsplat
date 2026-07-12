"""Descriptor matching on Metal.

Unit-norm descriptors mean squared L2 distance is 2 - 2*cos, so the whole
pairwise distance matrix is a single matmul — exactly what MLX/Metal is fast at.
We apply Lowe's ratio test and a mutual-nearest-neighbour check.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np


def _top2(dist: mx.array):
    """Return (best_idx, best_val, second_val) along axis=1 for each row."""
    i1 = mx.argmin(dist, axis=1)
    rows = mx.arange(dist.shape[0])
    best = dist[rows, i1]
    masked = mx.where(
        mx.arange(dist.shape[1])[None, :] == i1[:, None],
        mx.full(dist.shape, mx.inf), dist)
    second = mx.min(masked, axis=1)
    return i1, best, second


def match(descA: np.ndarray, descB: np.ndarray, ratio: float = 0.8,
          mutual: bool = True) -> np.ndarray:
    """Match two descriptor sets. Returns (M,2) int array of (iA, iB) indices."""
    if len(descA) == 0 or len(descB) == 0:
        return np.zeros((0, 2), np.int32)
    A = mx.array(descA)
    B = mx.array(descB)
    sim = A @ B.T                                     # cosine similarity
    dist = 2.0 - 2.0 * sim                            # squared L2 (unit norm)

    iB, best, second = _top2(dist)
    ratio_ok = best <= (ratio ** 2) * second          # Lowe test on squared dist
    ia = mx.arange(A.shape[0])
    ib = iB

    if mutual:
        jA, _, _ = _top2(dist.T)                       # B -> A best
        mutual_ok = jA[iB] == ia
        keep = ratio_ok & mutual_ok
    else:
        keep = ratio_ok

    keep = np.asarray(keep)
    pairs = np.stack([np.asarray(ia), np.asarray(ib)], axis=1)[keep]
    return pairs.astype(np.int32)
