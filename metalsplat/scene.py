"""Scene helpers: synthetic ground-truth scenes and camera rigs for the demo,
plus image save/load. The demo path needs no photos or COLMAP — it builds a known
Gaussian scene, renders views, and trains a fresh model to reconstruct them.
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx

from .camera import Camera
from .gaussians import GaussianModel
from . import rasterizer as R


def synthetic_scene(n: int = 1500, seed: int = 0) -> GaussianModel:
    """A colorful 'blobby' object: points on/near a sphere, colored by direction."""
    rng = np.random.default_rng(seed)
    u, v = rng.random(n), rng.random(n)
    theta = 2 * np.pi * u
    phi = np.arccos(2 * v - 1)
    r = 0.5 * (1.0 + 0.15 * np.sin(5 * theta) * np.sin(3 * phi))
    xyz = np.stack([
        r * np.sin(phi) * np.cos(theta),
        r * np.sin(phi) * np.sin(theta),
        r * np.cos(phi),
    ], axis=1).astype(np.float32)
    rgb = (0.5 + 0.5 * np.stack([
        np.sin(3 * theta), np.cos(2 * phi), np.sin(phi + theta)], 1)).astype(np.float32)
    return GaussianModel.from_points(xyz, rgb, sh_degree=0, init_scale=0.035)


def ring_cameras(n: int = 24, width: int = 200, height: int = 200,
                 radius: float = 2.2, fov: float = 0.9,
                 elevations=(0.2, -0.4, 0.7)) -> list[Camera]:
    cams = []
    for i in range(n):
        a = 2 * np.pi * i / n
        el = elevations[i % len(elevations)]
        eye = np.array([radius * np.cos(a), el, radius * np.sin(a)], np.float32)
        cams.append(Camera.look_at(eye, [0, 0, 0], [0, -1, 0], width, height, fov))
    return cams


def render_ground_truth(model: GaussianModel, cameras: list[Camera], sh_degree: int = 0):
    for c in cameras:
        out = R.render(model.means, model.scales, model.quats,
                       model.opacities, model.sh, c, sh_degree=sh_degree)
        mx.eval(out.image)
        c.image = out.image
    return cameras


def save_image(img: mx.array, path: str):
    from PIL import Image
    arr = np.clip(np.asarray(img) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def load_image(path: str, downscale: int = 1) -> mx.array:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if downscale > 1:
        im = im.resize((im.width // downscale, im.height // downscale), Image.LANCZOS)
    return mx.array(np.asarray(im, np.float32) / 255.0)
