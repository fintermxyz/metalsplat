"""Bundle adjustment via MLX autodiff (Metal).

Minimises robust reprojection error over all camera poses and 3D points at once.
Instead of hand-deriving the Jacobian (as Ceres/COLMAP do), we express the
reprojection residual in MLX ops and let `mx.grad` produce the gradient on the
GPU — the same autodiff-on-Metal approach the splat trainer uses. Optimised with
Adam. Camera 0 is held fixed to anchor the gauge.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from ..rasterizer import quats_to_rotmats


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """(3,3) rotation -> (4,) quaternion (w,x,y,z)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = np.argmax([R[0, 0], R[1, 1], R[2, 2]])
        if i == 0:
            s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1 - R[0, 0] + R[1, 1] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1 - R[0, 0] - R[1, 1] + R[2, 2]) * 2
            w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    return np.array([w, x, y, z], np.float32)


def _huber(r2: mx.array, delta: float) -> mx.array:
    """Huber loss given squared residual magnitude."""
    r = mx.sqrt(r2 + 1e-12)
    quad = 0.5 * r2
    lin = delta * (r - 0.5 * delta)
    return mx.where(r <= delta, quad, lin)


def bundle_adjust(
    quats: np.ndarray,        # (C,4) initial camera rotations (w2c)
    trans: np.ndarray,        # (C,3) initial camera translations (w2c)
    points: np.ndarray,       # (M,3) initial 3D points
    K: np.ndarray,            # (3,3) shared intrinsics
    obs_cam: np.ndarray,      # (Nobs,) camera index per observation
    obs_pt: np.ndarray,       # (Nobs,) point index per observation
    obs_uv: np.ndarray,       # (Nobs,2) measured pixel coords
    iters: int = 200,
    lr: float = 5e-3,
    huber_px: float = 2.0,
    fix_first: bool = True,
    verbose: bool = False,
):
    # python floats: np.float64 * mx.array would return a numpy array (numpy's
    # __mul__ wins), breaking the graph — keep intrinsics as plain floats.
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    cam = mx.array(obs_cam.astype(np.int32))
    pt = mx.array(obs_pt.astype(np.int32))
    uv = mx.array(obs_uv.astype(np.float32))
    delta = huber_px

    P = {
        "q": mx.array(quats.astype(np.float32)),
        "t": mx.array(trans.astype(np.float32)),
        "X": mx.array(points.astype(np.float32)),
    }
    q0 = P["q"][0:1]
    t0 = P["t"][0:1]

    def reproj(P):
        q = P["q"] / (mx.linalg.norm(P["q"], axis=-1, keepdims=True) + 1e-8)
        R = quats_to_rotmats(q)                      # (C,3,3)
        Rk = R[cam]                                   # (Nobs,3,3)
        Xk = P["X"][pt]                               # (Nobs,3)
        Xc = mx.sum(Rk * Xk[:, None, :], axis=-1) + P["t"][cam]  # (Nobs,3)
        z = mx.maximum(Xc[:, 2], 1e-4)
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
        return mx.stack([u, v], axis=-1)

    def loss_fn(P):
        pred = reproj(P)
        r2 = mx.sum((pred - uv) ** 2, axis=-1)
        return mx.mean(_huber(r2, delta))

    # simple Adam
    m = {k: mx.zeros_like(v) for k, v in P.items()}
    v = {k: mx.zeros_like(v) for k, v in P.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    grad_fn = mx.value_and_grad(loss_fn)

    for it in range(1, iters + 1):
        l, g = grad_fn(P)
        for k in P:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v[k] = b2 * v[k] + (1 - b2) * g[k] * g[k]
            mhat = m[k] / (1 - b1 ** it)
            vhat = v[k] / (1 - b2 ** it)
            P[k] = P[k] - lr * mhat / (mx.sqrt(vhat) + eps)
        if fix_first:
            P["q"] = mx.concatenate([q0, P["q"][1:]], axis=0)
            P["t"] = mx.concatenate([t0, P["t"][1:]], axis=0)
        mx.eval(P)
        if verbose and (it % 50 == 0 or it == 1):
            print(f"    BA iter {it:4d}  loss={float(l):.4f}")

    q = np.asarray(P["q"] / (mx.linalg.norm(P["q"], axis=-1, keepdims=True) + 1e-8))
    return q, np.asarray(P["t"]), np.asarray(P["X"]), float(loss_fn(P))


def mean_reproj_error(quats, trans, points, K, obs_cam, obs_pt, obs_uv) -> float:
    """RMS reprojection error in pixels (for reporting)."""
    R = np.asarray(quats_to_rotmats(mx.array(quats.astype(np.float32))))
    Xc = np.einsum("kij,kj->ki", R[obs_cam], points[obs_pt]) + trans[obs_cam]
    z = np.clip(Xc[:, 2], 1e-4, None)
    u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
    d = np.stack([u, v], 1) - obs_uv
    return float(np.sqrt((d ** 2).sum(1).mean()))
