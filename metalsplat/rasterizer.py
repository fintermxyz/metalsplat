"""Differentiable EWA Gaussian rasterizer (MLX / Metal).

Forward pass:
    1. transform means to camera space, project to screen (pinhole)
    2. build 3D covariance from scale+rotation, project to 2D covariance (EWA)
    3. invert 2D covariance -> conic
    4. sort splats front-to-back by depth
    5. alpha-composite with an exclusive cumulative-product transmittance scan

Everything is expressed in MLX array ops, so `mlx.core.grad` differentiates the
whole thing on the GPU (Metal) — that is what powers training. The pixel loop is
chunked so peak memory stays bounded for large images / splat counts.

This global (non-tiled) rasterizer is correct and fully differentiable; a tiled
custom-Metal-kernel variant lives in `metal_kernels.py` for raw preview speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from . import sh as _sh
from .camera import Camera


@dataclass
class RenderOutput:
    image: mx.array          # (H,W,3) in [0,1]
    alpha: mx.array          # (H,W)   accumulated opacity
    visible: mx.array        # (N,) bool, splats in front of the near plane
    radii: mx.array          # (N,) screen-space radius in pixels


def quats_to_rotmats(q: mx.array) -> mx.array:
    """(N,4) unit quaternion (w,x,y,z) -> (N,3,3) rotation matrices."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    rows = mx.stack(
        [
            mx.stack([r00, r01, r02], axis=-1),
            mx.stack([r10, r11, r12], axis=-1),
            mx.stack([r20, r21, r22], axis=-1),
        ],
        axis=1,
    )
    return rows  # (N,3,3)


def _cov3d(scale: mx.array, R: mx.array) -> mx.array:
    """scale (N,3), R (N,3,3) -> world covariance (N,3,3) = R S S^T R^T."""
    M = R * scale[:, None, :]          # scale columns: (N,3,3)
    return M @ mx.transpose(M, (0, 2, 1))


def render(
    means: mx.array,        # (N,3) world
    scales: mx.array,       # (N,3) log-scale
    quats: mx.array,        # (N,4) raw quaternion
    opacities: mx.array,    # (N,1) logit
    sh: mx.array,           # (N,K,3) SH coeffs
    cam: Camera,
    sh_degree: int = 0,
    bg: mx.array | None = None,
    near: float = 0.2,
    chunk: int = 8192,
) -> RenderOutput:
    W, H = cam.width, cam.height
    if bg is None:
        bg = mx.zeros((3,))

    # --- activations ---
    scale = mx.exp(scales)
    q = quats / (mx.linalg.norm(quats, axis=-1, keepdims=True) + 1e-8)
    opacity = mx.sigmoid(opacities)[:, 0]                     # (N,)

    # --- to camera space + project ---
    p_cam = means @ cam.R.T + cam.t                          # (N,3)
    z = p_cam[:, 2]
    visible = z > near
    z_safe = mx.where(visible, z, mx.ones_like(z))
    u = cam.fx * p_cam[:, 0] / z_safe + cam.cx
    v = cam.fy * p_cam[:, 1] / z_safe + cam.cy
    means2d = mx.stack([u, v], axis=-1)                      # (N,2)

    # --- 3D covariance -> 2D covariance (EWA) ---
    Rq = quats_to_rotmats(q)
    cov3d = _cov3d(scale, Rq)                                # (N,3,3)

    # projection jacobian J (N,2,3), combined with world->cam rotation W=cam.R
    fx, fy = cam.fx, cam.fy
    z2 = z_safe * z_safe
    zeros = mx.zeros_like(z)
    J = mx.stack(
        [
            mx.stack([fx / z_safe, zeros, -fx * p_cam[:, 0] / z2], axis=-1),
            mx.stack([zeros, fy / z_safe, -fy * p_cam[:, 1] / z2], axis=-1),
        ],
        axis=1,
    )                                                        # (N,2,3)
    T = J @ cam.R                                            # (N,2,3)
    cov2d = T @ cov3d @ mx.transpose(T, (0, 2, 1))           # (N,2,2)

    a = cov2d[:, 0, 0] + 0.3                                 # low-pass blur
    b = cov2d[:, 0, 1]
    c = cov2d[:, 1, 1] + 0.3
    det = a * c - b * b
    det = mx.where(mx.abs(det) < 1e-8, mx.full(det.shape, 1e-8), det)
    inv_det = 1.0 / det
    # conic = inverse covariance (symmetric): [[ci00, ci01],[ci01, ci11]]
    ci00 = c * inv_det
    ci01 = -b * inv_det
    ci11 = a * inv_det

    # screen-space radius (3 sigma) for culling / densification stats.
    # This is a non-differentiable statistic: detach it from the graph, else the
    # sqrt's infinite slope at its zero-clamp turns the zero cotangent from the
    # boolean culling comparisons into NaN and poisons a/c (hence the real image).
    mid = 0.5 * (a + c)
    disc = mx.sqrt(mx.maximum(mid * mid - det, 0.0))
    lam = mid + disc
    radii = mx.stop_gradient(mx.ceil(3.0 * mx.sqrt(mx.maximum(lam, 1e-8))))

    # --- view-dependent color ---
    dirs = means - cam.position
    dirs = dirs / (mx.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-8)
    color = mx.clip(_sh.eval_sh(sh, dirs, sh_degree), 0.0, None)   # (N,3)

    # cull: in front of camera and footprint intersects the image
    on_screen = (
        (u + radii > 0) & (u - radii < W) & (v + radii > 0) & (v - radii < H)
    )
    keep = visible & on_screen
    eff_opacity = mx.where(keep, opacity, mx.zeros_like(opacity))

    # --- depth sort, front-to-back (ordering is non-differentiable, by design) ---
    order = mx.argsort(mx.where(keep, z, mx.full(z.shape, 1e10)))
    order = mx.stop_gradient(order)
    u_s = u[order]
    v_s = v[order]
    ci00_s, ci01_s, ci11_s = ci00[order], ci01[order], ci11[order]
    op_s = eff_opacity[order]
    col_s = color[order]                                    # (N,3)

    # --- pixel grid ---
    ys, xs = mx.meshgrid(mx.arange(H), mx.arange(W), indexing="ij")
    px = (xs.reshape(-1) + 0.5)                             # (P,)
    py = (ys.reshape(-1) + 0.5)
    P = px.shape[0]

    img_chunks = []
    alpha_chunks = []
    for s in range(0, P, chunk):
        e = min(s + chunk, P)
        dx = px[s:e][:, None] - u_s[None, :]               # (p,N)
        dy = py[s:e][:, None] - v_s[None, :]
        power = -0.5 * (ci00_s[None, :] * dx * dx
                        + ci11_s[None, :] * dy * dy) \
                - ci01_s[None, :] * dx * dy
        power = mx.minimum(power, 0.0)
        alpha = mx.minimum(op_s[None, :] * mx.exp(power), 0.999)   # (p,N)

        trans = mx.cumprod(1.0 - alpha, axis=1, inclusive=False)   # exclusive T_i
        weight = alpha * trans                              # (p,N)
        rgb = weight @ col_s                                # (p,3)
        acc = mx.sum(weight, axis=1)                        # (p,)
        rgb = rgb + (1.0 - acc)[:, None] * bg[None, :]
        img_chunks.append(rgb)
        alpha_chunks.append(acc)

    image = mx.concatenate(img_chunks, axis=0).reshape(H, W, 3)
    alpha = mx.concatenate(alpha_chunks, axis=0).reshape(H, W)
    return RenderOutput(image=image, alpha=alpha, visible=keep, radii=radii)
