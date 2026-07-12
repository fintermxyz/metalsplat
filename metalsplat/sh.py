"""Spherical harmonics evaluation for view-dependent color (MLX).

We follow the standard 3DGS convention: color = SH_deg0 constant term plus
optional higher-order terms evaluated against the viewing direction.
Degree 0 alone (1 coefficient / channel) is a plain RGB albedo and is enough
to train a recognisable scene; degrees 1-3 add view dependence.
"""

import mlx.core as mx

# SH basis constants (real spherical harmonics, same as the reference 3DGS impl).
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
]
C3 = [
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
]

# number of SH coefficients per channel for a given max degree
def num_sh_coeffs(degree: int) -> int:
    return (degree + 1) ** 2


def rgb_to_sh0(rgb: mx.array) -> mx.array:
    """Convert plain RGB in [0,1] to the degree-0 SH coefficient."""
    return (rgb - 0.5) / C0


def sh0_to_rgb(sh0: mx.array) -> mx.array:
    return sh0 * C0 + 0.5


def eval_sh(sh: mx.array, dirs: mx.array, degree: int) -> mx.array:
    """Evaluate SH color.

    Args:
        sh:   (N, K, 3) coefficients where K == num_sh_coeffs(degree)
        dirs: (N, 3) unit view directions (from gaussian toward camera)
        degree: active SH degree (0..3)
    Returns:
        (N, 3) radiance (not yet clamped/offset).
    """
    result = C0 * sh[:, 0]
    if degree >= 1:
        x = dirs[:, 0:1]
        y = dirs[:, 1:2]
        z = dirs[:, 2:3]
        result = result - C1 * y * sh[:, 1] + C1 * z * sh[:, 2] - C1 * x * sh[:, 3]
        if degree >= 2:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = (
                result
                + C2[0] * xy * sh[:, 4]
                + C2[1] * yz * sh[:, 5]
                + C2[2] * (2.0 * zz - xx - yy) * sh[:, 6]
                + C2[3] * xz * sh[:, 7]
                + C2[4] * (xx - yy) * sh[:, 8]
            )
            if degree >= 3:
                result = (
                    result
                    + C3[0] * y * (3 * xx - yy) * sh[:, 9]
                    + C3[1] * xy * z * sh[:, 10]
                    + C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
                    + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
                    + C3[4] * x * (4 * zz - xx - yy) * sh[:, 13]
                    + C3[5] * z * (xx - yy) * sh[:, 14]
                    + C3[6] * x * (xx - 3 * yy) * sh[:, 15]
                )
    return result + 0.5
