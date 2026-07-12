"""SuperPoint keypoint detector + descriptor, running in MLX (Metal).

The VGG-style CNN forward pass is pure MLX and executes on the GPU. Weights are
converted once from the MagicLeap PyTorch checkpoint (superpoint_v1.pth). Only the
tiny keypoint threshold/NMS bookkeeping touches the CPU.

Reference: DeTone, Malisiewicz, Rabinovich, "SuperPoint" (2018).
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np

_CONV_LAYERS = [
    "conv1a", "conv1b", "conv2a", "conv2b",
    "conv3a", "conv3b", "conv4a", "conv4b",
    "convPa", "convPb", "convDa", "convDb",
]


def _load_weights(path: str) -> dict:
    """Load the torch checkpoint and convert conv weights to MLX NHWC layout."""
    import torch  # only needed to read the .pth
    sd = torch.load(path, map_location="cpu", weights_only=True)
    w = {}
    for name in _CONV_LAYERS:
        # torch conv weight: (out, in, kh, kw) -> MLX: (out, kh, kw, in)
        wt = sd[f"{name}.weight"].numpy()
        w[f"{name}.w"] = mx.array(np.transpose(wt, (0, 2, 3, 1)).astype(np.float32))
        w[f"{name}.b"] = mx.array(sd[f"{name}.bias"].numpy().astype(np.float32))
    return w


class SuperPoint:
    def __init__(self, weights_path: str, conf_thresh: float = 0.015,
                 nms_radius: int = 4, max_keypoints: int = 2048, border: int = 8):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"SuperPoint weights not found: {weights_path}\n"
                "download: curl -L -o weights/superpoint_v1.pth "
                "https://github.com/magicleap/SuperPointPretrainedNetwork/raw/master/superpoint_v1.pth")
        self.w = _load_weights(weights_path)
        self.conf_thresh = conf_thresh
        self.nms_radius = nms_radius
        self.max_keypoints = max_keypoints
        self.border = border

    # -- CNN forward (Metal) ---------------------------------------------
    def _conv(self, x, name, relu=True):
        y = mx.conv2d(x, self.w[f"{name}.w"], stride=1, padding=1) + self.w[f"{name}.b"]
        return mx.maximum(y, 0.0) if relu else y

    def _conv1(self, x, name, relu=True):  # 1x1 conv, no padding
        y = mx.conv2d(x, self.w[f"{name}.w"], stride=1, padding=0) + self.w[f"{name}.b"]
        return mx.maximum(y, 0.0) if relu else y

    @staticmethod
    def _pool(x):  # 2x2 max pool, stride 2  (NHWC)
        n, h, wi, c = x.shape
        x = x[:, : h - h % 2, : wi - wi % 2, :]
        h2, w2 = x.shape[1] // 2, x.shape[2] // 2
        return x.reshape(n, h2, 2, w2, 2, c).max(axis=(2, 4))

    def forward_maps(self, gray: mx.array):
        """gray: (H,W) in [0,1] -> (semi logits (Hc,Wc,65), desc (Hc,Wc,256))."""
        x = gray[None, :, :, None]                       # NHWC, 1 channel
        x = self._conv(x, "conv1a"); x = self._conv(x, "conv1b"); x = self._pool(x)
        x = self._conv(x, "conv2a"); x = self._conv(x, "conv2b"); x = self._pool(x)
        x = self._conv(x, "conv3a"); x = self._conv(x, "conv3b"); x = self._pool(x)
        x = self._conv(x, "conv4a"); x = self._conv(x, "conv4b")
        cpa = self._conv(x, "convPa"); semi = self._conv1(cpa, "convPb", relu=False)
        cda = self._conv(x, "convDa"); desc = self._conv1(cda, "convDb", relu=False)
        desc = desc / (mx.linalg.norm(desc, axis=-1, keepdims=True) + 1e-8)
        return semi[0], desc[0]

    def heatmap(self, semi: mx.array) -> mx.array:
        """semi (Hc,Wc,65) -> dense keypoint heatmap (H,W) via softmax + depth-to-space."""
        prob = mx.softmax(semi, axis=-1)[:, :, :64]      # drop dustbin
        Hc, Wc, _ = prob.shape
        prob = prob.reshape(Hc, Wc, 8, 8)
        prob = mx.transpose(prob, (0, 2, 1, 3))          # (Hc,8,Wc,8)
        return prob.reshape(Hc * 8, Wc * 8)

    # -- detection (Metal forward, tiny CPU NMS) --------------------------
    def detect(self, gray_np: np.ndarray):
        """gray_np: (H,W) float [0,1]. Returns (kpts (N,2) xy, scores (N,), desc (N,256))."""
        H, W = gray_np.shape
        Hp, Wp = H - H % 8, W - W % 8                    # crop to /8
        gray_np = gray_np[:Hp, :Wp]
        gray = mx.array(gray_np.astype(np.float32))
        semi, desc = self.forward_maps(gray)
        hm = np.asarray(self.heatmap(semi))              # (Hp,Wp) -> CPU

        ys, xs = np.where(hm > self.conf_thresh)
        if len(xs) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0,), np.float32), np.zeros((0, 256), np.float32)
        scores = hm[ys, xs]
        pts = np.stack([xs, ys, scores], axis=1)         # (M,3)
        pts = _nms_fast(pts, Hp, Wp, self.nms_radius, self.border)
        if len(pts) > self.max_keypoints:
            pts = pts[np.argsort(-pts[:, 2])[: self.max_keypoints]]

        kpts = pts[:, :2].astype(np.float32)             # xy in full-res pixels
        scores = pts[:, 2].astype(np.float32)
        descs = _sample_descriptors(np.asarray(desc), kpts, Hp, Wp)
        return kpts, scores, descs


def _nms_fast(pts: np.ndarray, H: int, W: int, radius: int, border: int) -> np.ndarray:
    """Grid-based non-max suppression (SuperPoint-style)."""
    grid = np.zeros((H, W), np.int32)
    order = np.argsort(-pts[:, 2])
    pts = pts[order]
    xs = pts[:, 0].astype(int); ys = pts[:, 1].astype(int)
    grid[ys, xs] = 1
    keep = []
    for i in range(len(pts)):
        x, y = xs[i], ys[i]
        if grid[y, x] != 1:
            continue
        x0, x1 = max(0, x - radius), min(W, x + radius + 1)
        y0, y1 = max(0, y - radius), min(H, y + radius + 1)
        grid[y0:y1, x0:x1] = -1
        grid[y, x] = 2
        if border <= x < W - border and border <= y < H - border:
            keep.append(pts[i])
    return np.array(keep, np.float32) if keep else pts[:0]


def _sample_descriptors(desc_grid: np.ndarray, kpts: np.ndarray, H: int, W: int) -> np.ndarray:
    """Bilinear-sample the (Hc,Wc,256) descriptor grid at keypoint locations."""
    Hc, Wc, D = desc_grid.shape
    gx = kpts[:, 0] / 8.0 - 0.5
    gy = kpts[:, 1] / 8.0 - 0.5
    x0 = np.clip(np.floor(gx).astype(int), 0, Wc - 1)
    y0 = np.clip(np.floor(gy).astype(int), 0, Hc - 1)
    x1 = np.clip(x0 + 1, 0, Wc - 1)
    y1 = np.clip(y0 + 1, 0, Hc - 1)
    wx = np.clip(gx - x0, 0, 1)[:, None]
    wy = np.clip(gy - y0, 0, 1)[:, None]
    d = (desc_grid[y0, x0] * (1 - wx) * (1 - wy)
         + desc_grid[y0, x1] * wx * (1 - wy)
         + desc_grid[y1, x0] * (1 - wx) * wy
         + desc_grid[y1, x1] * wx * wy)
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
    return d.astype(np.float32)
