"""Smoke + correctness tests for the metalsplat pipeline."""

import os
import tempfile

import numpy as np
import mlx.core as mx

try:
    import pytest
except ImportError:  # tests also run without pytest via the __main__ block
    pytest = None

from metalsplat.gaussians import GaussianModel
from metalsplat.camera import Camera
from metalsplat import rasterizer as R
from metalsplat import metal_kernels as MK
from metalsplat import io, scene
from metalsplat.trainer import Trainer, TrainConfig


def _cam(res=64):
    return Camera.look_at([0, 0, -3], [0, 0, 0], [0, -1, 0], res, res, 1.0)


def test_render_shape_and_range():
    g = GaussianModel.random(200, extent=0.6, sh_degree=0)
    out = R.render(g.means, g.scales, g.quats, g.opacities, g.sh, _cam(), sh_degree=0)
    mx.eval(out.image)
    assert out.image.shape == (64, 64, 3)
    assert float(out.image.min()) >= 0.0


def test_gradients_are_finite():
    g = GaussianModel.random(150, extent=0.6, sh_degree=0)
    cam = _cam()
    target = mx.zeros((64, 64, 3))

    def loss(p):
        o = R.render(p["means"], p["scales"], p["quats"], p["opacities"], p["sh"],
                     cam, sh_degree=0)
        return mx.mean((o.image - target) ** 2)

    grads = mx.grad(loss)(g.params())
    mx.eval(grads)
    for k, v in grads.items():
        assert bool(mx.all(mx.isfinite(v))), f"non-finite grad in {k}"


def test_metal_kernel_matches_reference():
    g = GaussianModel.random(1000, extent=0.6, sh_degree=0)
    cam = _cam(128)
    a = R.render(g.means, g.scales, g.quats, g.opacities, g.sh, cam, sh_degree=0).image
    b = MK.render_metal(g, cam, sh_degree=0)
    mx.eval(a, b)
    assert float(mx.mean(mx.abs(a - b))) < 0.02


def test_training_reduces_loss():
    gt = scene.synthetic_scene(n=300)
    cams = scene.ring_cameras(n=6, width=48, height=48)
    scene.render_ground_truth(gt, cams)
    model = GaussianModel.random(500, extent=1.0, sh_degree=0)
    tr = Trainer(model, TrainConfig(iterations=120, densify=False, lambda_ssim=0.0,
                                    log_interval=1000))

    def total_loss():
        s = 0.0
        for c in cams:
            o = R.render(model.means, model.scales, model.quats, model.opacities,
                         model.sh, c, sh_degree=0)
            s += float(mx.mean((o.image - c.image) ** 2))
        return s

    before = total_loss()
    tr.train(cams, progress=False)
    after = total_loss()
    assert after < before * 0.5, f"loss did not drop enough: {before:.4f} -> {after:.4f}"


def test_ply_roundtrip():
    g = GaussianModel.random(100, extent=0.5, sh_degree=1)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.ply")
        io.write_ply(g, path)
        g2 = io.read_ply(path, sh_degree=1)
        assert g2.count == g.count
        assert np.allclose(np.asarray(g.means), np.asarray(g2.means), atol=1e-5)
        assert np.allclose(np.asarray(g.scales), np.asarray(g2.scales), atol=1e-5)


def test_splat_export_size():
    g = GaussianModel.random(50, extent=0.5, sh_degree=0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.splat")
        io.write_splat(g, path)
        assert os.path.getsize(path) == 50 * 32  # 32 bytes / gaussian


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
