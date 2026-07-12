"""Two-view geometry: essential matrix, RANSAC, pose, triangulation.

The heavy step at scale — scoring every hypothesis against every correspondence
(Sampson distance) — is batched on Metal via MLX. The small per-hypothesis linear
algebra (8-point SVD, pose/triangulation DLT) runs on CPU with NumPy; these are
tiny and standard even in GPU SfM stacks.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np


def to_homo(p: np.ndarray) -> np.ndarray:
    return np.concatenate([p, np.ones((len(p), 1), p.dtype)], axis=1)


def normalize_rays(p: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixel points -> normalized camera rays (K^-1 x), returned as (N,3)."""
    Kinv = np.linalg.inv(K)
    return (Kinv @ to_homo(p).T).T


def _hartley_T(pts2d: np.ndarray) -> np.ndarray:
    """Isotropic normalization transform: centroid 0, mean distance sqrt(2)."""
    c = pts2d.mean(axis=0)
    d = np.sqrt(((pts2d - c) ** 2).sum(axis=1)).mean() + 1e-12
    s = np.sqrt(2) / d
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]], np.float64)


def eight_point(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Estimate essential matrix from normalized rays (>=8 correspondences).

    Uses Hartley isotropic pre-normalization for numerical conditioning.
    """
    a1 = x1[:, :2] / x1[:, 2:3]
    a2 = x2[:, :2] / x2[:, 2:3]
    T1, T2 = _hartley_T(a1), _hartley_T(a2)
    n1 = (T1 @ to_homo(a1).T).T
    n2 = (T2 @ to_homo(a2).T).T

    A = np.stack([
        n2[:, 0] * n1[:, 0], n2[:, 0] * n1[:, 1], n2[:, 0],
        n2[:, 1] * n1[:, 0], n2[:, 1] * n1[:, 1], n2[:, 1],
        n1[:, 0], n1[:, 1], np.ones(len(n1)),
    ], axis=1)
    _, _, Vt = np.linalg.svd(A)
    E = Vt[-1].reshape(3, 3)
    E = T2.T @ E @ T1                       # undo normalization
    # project to essential manifold: singular values -> (1,1,0)
    U, _, Vt2 = np.linalg.svd(E)
    E = U @ np.diag([1.0, 1.0, 0.0]) @ Vt2
    return E


def _sampson_batch(E: mx.array, x1: mx.array, x2: mx.array) -> mx.array:
    """Sampson distances for hypotheses E (S,3,3) vs points x1,x2 (N,3) -> (S,N)."""
    Ex1 = mx.einsum("sij,nj->sni", E, x1)          # (S,N,3)
    Etx2 = mx.einsum("sji,nj->sni", E, x2)         # E^T x2
    x2Ex1 = mx.sum(x2[None] * Ex1, axis=-1)        # (S,N)
    denom = (Ex1[..., 0] ** 2 + Ex1[..., 1] ** 2
             + Etx2[..., 0] ** 2 + Etx2[..., 1] ** 2)
    return (x2Ex1 ** 2) / (denom + 1e-12)


def ransac_essential(p1: np.ndarray, p2: np.ndarray, K: np.ndarray,
                     iters: int = 800, thresh_px: float = 1.5, seed: int = 0):
    """RANSAC essential matrix. Returns (E, inlier_mask). GPU-scored hypotheses."""
    n = len(p1)
    x1 = normalize_rays(p1, K).astype(np.float32)
    x2 = normalize_rays(p2, K).astype(np.float32)
    # Sampson threshold in normalized units (approx pixel/focal)
    f = 0.5 * (K[0, 0] + K[1, 1])
    thr = (thresh_px / f) ** 2

    rng = np.random.default_rng(seed)
    hyps = []
    for _ in range(iters):
        idx = rng.choice(n, size=8, replace=False)
        try:
            E = eight_point(x1[idx], x2[idx])
        except np.linalg.LinAlgError:
            continue
        if np.all(np.isfinite(E)):
            hyps.append(E)
    if not hyps:
        raise RuntimeError("RANSAC found no valid hypotheses")

    E_batch = mx.array(np.stack(hyps).astype(np.float32))
    s = _sampson_batch(E_batch, mx.array(x1), mx.array(x2))    # (S,N) on Metal
    inliers = (s < thr)
    counts = mx.sum(inliers, axis=1)
    best = int(mx.argmax(counts))
    best_mask = np.asarray(inliers[best])
    best_E = hyps[best]

    # Guarded local optimization (LO-RANSAC): refit on the consensus set to grow
    # the inlier count, but always keep the *best* consensus ever seen and never
    # adopt a refit that shrinks it (the consensus set of a biased minimal sample
    # can be a degenerate configuration that destabilizes a plain refit).
    x1m, x2m = mx.array(x1), mx.array(x2)
    cur_mask = best_mask
    for _ in range(10):
        if cur_mask.sum() < 8:
            break
        E_new = eight_point(x1[cur_mask], x2[cur_mask])
        s2 = np.asarray(_sampson_batch(mx.array(E_new[None]), x1m, x2m)[0])
        new_mask = s2 < thr
        if new_mask.sum() > best_mask.sum():
            best_E, best_mask = E_new, new_mask
        if new_mask.sum() <= cur_mask.sum():
            break                       # no progress: stop, keep best-so-far
        cur_mask = new_mask
    return best_E, best_mask


def decompose_essential(E: np.ndarray, x1: np.ndarray, x2: np.ndarray):
    """Recover (R, t) from essential matrix via cheirality on normalized rays."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1] *= -1
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float64)
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    t = U[:, 2]
    candidates = [(R1, t), (R1, -t), (R2, t), (R2, -t)]

    best, best_cnt = None, -1
    for R, tt in candidates:
        n_front = _cheirality_count(R, tt, x1, x2)
        if n_front > best_cnt:
            best_cnt, best = n_front, (R, tt)
    R, t = best
    return R.astype(np.float32), t.astype(np.float32)


def _cheirality_count(R, t, x1, x2) -> int:
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, t.reshape(3, 1)])
    X = triangulate(P1, P2, x1, x2)
    z1 = X[:, 2]
    X2 = (R @ X.T + t.reshape(3, 1)).T
    z2 = X2[:, 2]
    return int(np.sum((z1 > 0) & (z2 > 0)))


def pnp_dlt(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Linear DLT camera pose from >=6 3D-2D correspondences (normalized rays x).

    Returns 3x4 [R|t] with R orthonormalized. x are normalized rays (K^-1 applied).
    """
    xn = x[:, :2] / x[:, 2:3]
    n = len(X)
    A = np.zeros((2 * n, 12))
    for i in range(n):
        Xh = np.append(X[i], 1.0)
        u, v = xn[i]
        A[2 * i] = np.concatenate([Xh, np.zeros(4), -u * Xh])
        A[2 * i + 1] = np.concatenate([np.zeros(4), Xh, -v * Xh])
    _, _, Vt = np.linalg.svd(A)
    P = Vt[-1].reshape(3, 4)
    R = P[:, :3]
    U, s, Vt2 = np.linalg.svd(R)             # orthonormalize R
    scale = 1.0 / (np.mean(s) + 1e-12)
    Rn = U @ Vt2
    t = P[:, 3] * scale
    if np.linalg.det(Rn) < 0:
        Rn, t = -Rn, -t
    return np.hstack([Rn, t.reshape(3, 1)])


def pnp_ransac(X: np.ndarray, p: np.ndarray, K: np.ndarray,
               iters: int = 500, thresh_px: float = 3.0, seed: int = 0):
    """RANSAC PnP. X: (N,3) points, p: (N,2) pixels. Returns (R, t, inlier_mask)."""
    n = len(X)
    x = normalize_rays(p, K)
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    best_mask, best_P = np.zeros(n, bool), None
    for _ in range(iters):
        if n < 6:
            break
        idx = rng.choice(n, 6, replace=False)
        try:
            P = pnp_dlt(X[idx], x[idx])
        except np.linalg.LinAlgError:
            continue
        Xc = (P[:, :3] @ X.T + P[:, 3:4]).T
        z = np.clip(Xc[:, 2], 1e-6, None)
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
        err = np.sqrt((u - p[:, 0]) ** 2 + (v - p[:, 1]) ** 2)
        mask = (err < thresh_px) & (Xc[:, 2] > 0)
        if mask.sum() > best_mask.sum():
            best_mask, best_P = mask, P
    if best_P is None or best_mask.sum() < 6:
        return None, None, best_mask
    P = pnp_dlt(X[best_mask], x[best_mask])       # refit on inliers
    return P[:, :3].astype(np.float32), P[:, 3].astype(np.float32), best_mask


def triangulate(P1: np.ndarray, P2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Linear DLT triangulation. x1,x2 normalized rays (N,3). Returns (N,3) points."""
    n = len(x1)
    X = np.zeros((n, 3), np.float64)
    for i in range(n):
        A = np.stack([
            x1[i, 0] * P1[2] - P1[0],
            x1[i, 1] * P1[2] - P1[1],
            x2[i, 0] * P2[2] - P2[0],
            x2[i, 1] * P2[2] - P2[1],
        ])
        _, _, Vt = np.linalg.svd(A)
        Xh = Vt[-1]
        X[i] = Xh[:3] / Xh[3]
    return X
