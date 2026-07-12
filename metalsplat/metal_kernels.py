"""Hand-written Metal compute kernel for fast forward rasterization.

MLX already dispatches every array op to Metal, but the per-pixel alpha-compositing
loop is a place where a custom kernel wins big: one GPU thread owns one pixel and
walks the depth-sorted splats with a register-resident running color/transmittance,
avoiding the large (pixels x splats) intermediate tensors the differentiable path
materialises. This path is NOT differentiable — it's for preview and export.
"""

from __future__ import annotations

import mlx.core as mx

from .camera import Camera
from . import sh as _sh
from . import rasterizer as R

_BLEND_SRC = r"""
    uint pid = thread_position_in_grid.x;
    int W = params[0];
    int H = params[1];
    int N = params[2];
    if ((int)pid >= W * H) return;

    float px = (float)(pid % W) + 0.5f;
    float py = (float)(pid / W) + 0.5f;

    float3 C = float3(0.0f, 0.0f, 0.0f);
    float T = 1.0f;

    for (int i = 0; i < N; ++i) {
        float dx = px - u[i];
        float dy = py - v[i];
        float power = -0.5f * (ci00[i] * dx * dx + ci11[i] * dy * dy)
                      - ci01[i] * dx * dy;
        if (power > 0.0f) continue;
        float a = op[i] * exp(power);
        a = min(a, 0.999f);
        if (a < 0.00392f) continue;              // < 1/255
        float w = a * T;
        C.x += w * col[3 * i + 0];
        C.y += w * col[3 * i + 1];
        C.z += w * col[3 * i + 2];
        T *= (1.0f - a);
        if (T < 1e-4f) break;                    // pixel saturated
    }

    C.x += T * bg[0];
    C.y += T * bg[1];
    C.z += T * bg[2];
    out[3 * pid + 0] = C.x;
    out[3 * pid + 1] = C.y;
    out[3 * pid + 2] = C.z;
"""

_blend_kernel = mx.fast.metal_kernel(
    name="splat_blend",
    input_names=["u", "v", "ci00", "ci01", "ci11", "op", "col", "bg", "params"],
    output_names=["out"],
    source=_BLEND_SRC,
)


def render_metal(model, cam: Camera, sh_degree: int = 0, bg=None, near: float = 0.2) -> mx.array:
    """Fast forward render -> (H,W,3). Uses the custom Metal blend kernel."""
    W, H = cam.width, cam.height
    if bg is None:
        bg = mx.zeros((3,))

    means, scales, quats = model.means, model.scales, model.quats
    opacities, sh = model.opacities, model.sh

    scale = mx.exp(scales)
    q = quats / (mx.linalg.norm(quats, axis=-1, keepdims=True) + 1e-8)
    p_cam = means @ cam.R.T + cam.t
    z = p_cam[:, 2]
    visible = z > near
    z_safe = mx.where(visible, z, mx.ones_like(z))
    u = cam.fx * p_cam[:, 0] / z_safe + cam.cx
    v = cam.fy * p_cam[:, 1] / z_safe + cam.cy

    Rq = R.quats_to_rotmats(q)
    cov3d = R._cov3d(scale, Rq)
    fx, fy = cam.fx, cam.fy
    z2 = z_safe * z_safe
    zeros = mx.zeros_like(z)
    J = mx.stack([
        mx.stack([fx / z_safe, zeros, -fx * p_cam[:, 0] / z2], axis=-1),
        mx.stack([zeros, fy / z_safe, -fy * p_cam[:, 1] / z2], axis=-1),
    ], axis=1)
    T = J @ cam.R
    cov2d = T @ cov3d @ mx.transpose(T, (0, 2, 1))
    a = cov2d[:, 0, 0] + 0.3
    b = cov2d[:, 0, 1]
    c = cov2d[:, 1, 1] + 0.3
    det = a * c - b * b
    det = mx.where(mx.abs(det) < 1e-8, mx.full(det.shape, 1e-8), det)
    inv = 1.0 / det
    ci00, ci01, ci11 = c * inv, -b * inv, a * inv

    dirs = means - cam.position
    dirs = dirs / (mx.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-8)
    color = mx.clip(_sh.eval_sh(sh, dirs, sh_degree), 0.0, 1.0)
    opacity = mx.where(visible, mx.sigmoid(opacities)[:, 0], mx.zeros_like(z))

    order = mx.argsort(mx.where(visible, z, mx.full(z.shape, 1e10)))
    u, v = u[order], v[order]
    ci00, ci01, ci11 = ci00[order], ci01[order], ci11[order]
    opacity = opacity[order]
    color = color[order].reshape(-1)
    N = means.shape[0]
    params = mx.array([W, H, N], dtype=mx.int32)

    P = W * H
    tg = 256
    grid = ((P + tg - 1) // tg) * tg
    out = _blend_kernel(
        inputs=[u, v, ci00, ci01, ci11, opacity, color, bg, params],
        grid=(grid, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(P * 3,)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(H, W, 3)
