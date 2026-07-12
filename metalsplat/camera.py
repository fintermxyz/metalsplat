"""Pinhole camera model (MLX-friendly).

Stores a world-to-camera rotation R (3x3) and translation t (3,), plus pinhole
intrinsics (fx, fy, cx, cy) and image size. Convention matches COLMAP/3DGS:
camera looks down +Z in camera space, y down, x right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np


@dataclass
class Camera:
    R: mx.array          # (3,3) world-to-camera rotation
    t: mx.array          # (3,)  world-to-camera translation
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    image: mx.array | None = None  # (H,W,3) float32 in [0,1], ground truth
    name: str = ""

    @property
    def position(self) -> mx.array:
        """Camera center in world coordinates: C = -R^T t."""
        return -(self.R.T @ self.t)

    def world_to_cam(self, pts: mx.array) -> mx.array:
        return pts @ self.R.T + self.t

    @staticmethod
    def from_fov(
        R: np.ndarray,
        t: np.ndarray,
        width: int,
        height: int,
        fov_x: float,
        image: np.ndarray | None = None,
        name: str = "",
    ) -> "Camera":
        fx = 0.5 * width / math.tan(0.5 * fov_x)
        fy = fx
        img = None
        if image is not None:
            img = mx.array(np.asarray(image, dtype=np.float32))
        return Camera(
            R=mx.array(np.asarray(R, np.float32)),
            t=mx.array(np.asarray(t, np.float32)),
            fx=fx, fy=fy, cx=width / 2.0, cy=height / 2.0,
            width=width, height=height, image=img, name=name,
        )

    @staticmethod
    def look_at(
        eye: np.ndarray,
        target: np.ndarray,
        up: np.ndarray,
        width: int,
        height: int,
        fov_x: float,
    ) -> "Camera":
        eye = np.asarray(eye, np.float32)
        f = target - eye
        f = f / (np.linalg.norm(f) + 1e-8)          # forward (+z cam)
        r = np.cross(f, up)
        r = r / (np.linalg.norm(r) + 1e-8)          # right (+x cam)
        u = np.cross(f, r)                           # down (+y cam)
        R = np.stack([r, u, f], axis=0).astype(np.float32)  # world->cam
        t = -R @ eye
        return Camera.from_fov(R, t, width, height, fov_x)
