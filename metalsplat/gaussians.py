"""GaussianModel — the trainable set of 3D Gaussians (MLX arrays).

Each Gaussian stores raw (pre-activation) parameters so that the optimizer
works in an unconstrained space:

    means     (N,3)      xyz, world space              -> used directly
    scales    (N,3)      log-scale                     -> exp() for real scale
    quats     (N,4)      rotation (unnormalised)       -> normalize() for unit q
    opacities (N,1)      logit                         -> sigmoid() for alpha
    sh        (N,K,3)    spherical-harmonic color coeffs (K = (deg+1)^2)

Activations are applied inside the rasterizer, not here, so gradients flow
back into the raw parameters.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from . import sh as _sh


class GaussianModel:
    def __init__(self, sh_degree: int = 3):
        self.max_sh_degree = sh_degree
        self.active_sh_degree = 0  # curriculum: raised during training
        self.means = mx.zeros((0, 3))
        self.scales = mx.zeros((0, 3))
        self.quats = mx.zeros((0, 4))
        self.opacities = mx.zeros((0, 1))
        self.sh = mx.zeros((0, _sh.num_sh_coeffs(sh_degree), 3))

    # -- construction ------------------------------------------------------
    @property
    def count(self) -> int:
        return self.means.shape[0]

    def params(self) -> dict:
        return {
            "means": self.means,
            "scales": self.scales,
            "quats": self.quats,
            "opacities": self.opacities,
            "sh": self.sh,
        }

    def update(self, params: dict):
        self.means = params["means"]
        self.scales = params["scales"]
        self.quats = params["quats"]
        self.opacities = params["opacities"]
        self.sh = params["sh"]

    @classmethod
    def from_points(
        cls,
        xyz: np.ndarray,
        rgb: np.ndarray | None = None,
        sh_degree: int = 3,
        init_scale: float | None = None,
    ) -> "GaussianModel":
        """Initialise Gaussians at a sparse point cloud (COLMAP points or random)."""
        m = cls(sh_degree)
        n = xyz.shape[0]
        xyz = np.asarray(xyz, dtype=np.float32)
        m.means = mx.array(xyz)

        # isotropic init scale = mean nearest-neighbour distance (cheap estimate)
        if init_scale is None:
            init_scale = _mean_nn_dist(xyz)
        log_s = float(np.log(max(init_scale, 1e-6)))
        m.scales = mx.full((n, 3), log_s)

        q = np.zeros((n, 4), dtype=np.float32)
        q[:, 0] = 1.0  # identity quaternion (w,x,y,z)
        m.quats = mx.array(q)

        m.opacities = mx.full((n, 1), _inverse_sigmoid(0.1))

        K = _sh.num_sh_coeffs(sh_degree)
        sh = np.zeros((n, K, 3), dtype=np.float32)
        if rgb is not None:
            rgb = np.asarray(rgb, dtype=np.float32)
            if rgb.max() > 1.0:
                rgb = rgb / 255.0
            sh[:, 0, :] = np.asarray(_sh.rgb_to_sh0(mx.array(rgb)))
        m.sh = mx.array(sh)
        return m

    @classmethod
    def random(cls, n: int, extent: float = 1.0, sh_degree: int = 3) -> "GaussianModel":
        rng = np.random.default_rng(0)
        xyz = (rng.random((n, 3), dtype=np.float32) - 0.5) * 2 * extent
        rgb = rng.random((n, 3), dtype=np.float32)
        return cls.from_points(xyz, rgb, sh_degree, init_scale=extent / (n ** (1 / 3)))

    def oneup_sh_degree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    # -- io helpers --------------------------------------------------------
    def scaling(self) -> mx.array:
        return mx.exp(self.scales)

    def opacity(self) -> mx.array:
        return mx.sigmoid(self.opacities)

    def normalized_quats(self) -> mx.array:
        return self.quats / (mx.linalg.norm(self.quats, axis=-1, keepdims=True) + 1e-8)


def _inverse_sigmoid(x: float) -> float:
    return float(np.log(x / (1 - x)))


def _mean_nn_dist(xyz: np.ndarray, sample: int = 2000) -> float:
    """Rough mean nearest-neighbour distance for scale init (subsampled O(n^2))."""
    n = xyz.shape[0]
    if n <= 1:
        return 0.01
    idx = np.random.default_rng(0).choice(n, size=min(sample, n), replace=False)
    pts = xyz[idx]
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nn = np.sqrt(d2.min(axis=1))
    return float(np.clip(np.mean(nn), 1e-4, None))
