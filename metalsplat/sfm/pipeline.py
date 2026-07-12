"""End-to-end Metal SfM: an image folder -> cameras + sparse points.

This is the drop-in COLMAP replacement. It detects SuperPoint features on every
image (Metal CNN), matches all pairs (Metal matmul), runs incremental
reconstruction + autodiff bundle adjustment, and returns metalsplat `Camera`s and
an initial coloured point cloud — the exact inputs the trainer expects.
"""

from __future__ import annotations

import glob
import math
import os

import numpy as np
import mlx.core as mx

from ..camera import Camera
from .superpoint import SuperPoint
from . import matching
from .reconstruct import reconstruct


def _list_images(image_dir: str):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(image_dir, e))
    return sorted(set(files))


def _load(path: str, max_dim: int):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    scale = 1.0
    if max(im.width, im.height) > max_dim:
        scale = max_dim / max(im.width, im.height)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    rgb = np.asarray(im, np.float32) / 255.0
    gray = rgb.mean(axis=2)
    return rgb, gray


def _pairs_to_match(n: int, window: int | None, kf_stride: int):
    """Which image pairs to match. window=None -> exhaustive; else sequential
    window + sparse keyframe loop-closure pairs (for ordered captures)."""
    if window is None:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    pairs = set()
    for i in range(n):
        for j in range(i + 1, min(i + 1 + window, n)):
            pairs.add((i, j))
    kfs = list(range(0, n, kf_stride))
    for a in range(len(kfs)):
        for b in range(a + 1, len(kfs)):
            pairs.add((min(kfs[a], kfs[b]), max(kfs[a], kfs[b])))
    return sorted(pairs)


def run_metal_sfm(image_dir: str, focal: float | None = None, max_dim: int = 1024,
                  ratio: float = 0.85, window: int | None = None, kf_stride: int = 6,
                  max_keypoints: int = 4096, verbose: bool = True):
    """Returns (cameras: list[Camera], points_xyz (M,3), points_rgb (M,3)).

    window: if set, only match each frame to the next `window` frames plus sparse
    keyframe loop-closure pairs — use for ordered/video captures to avoid the
    O(n^2) exhaustive match. Leave None for unordered photo sets.
    """
    paths = _list_images(image_dir)
    if len(paths) < 2:
        raise RuntimeError(f"need >=2 images in {image_dir}, found {len(paths)}")
    if verbose:
        print(f"[metal-sfm] {len(paths)} images")

    # --- detect features (Metal CNN) ---
    sp = SuperPoint("weights/superpoint_v1.pth", max_keypoints=max_keypoints)
    features, images, sizes = {}, {}, {}
    for idx, p in enumerate(paths):
        rgb, gray = _load(p, max_dim)
        kpts, scores, descs = sp.detect(gray)
        # sample color at keypoints for point-cloud coloring
        xy = np.clip(kpts.astype(int), [0, 0], [rgb.shape[1] - 1, rgb.shape[0] - 1])
        col = rgb[xy[:, 1], xy[:, 0]] if len(kpts) else np.zeros((0, 3), np.float32)
        features[idx] = (kpts, scores, descs, col)
        images[idx] = rgb
        sizes[idx] = (rgb.shape[1], rgb.shape[0])
        if verbose:
            print(f"  [{idx+1}/{len(paths)}] {os.path.basename(p)}: {len(kpts)} keypoints")

    # --- intrinsics (shared): estimate focal from a default FOV if unknown ---
    W, H = sizes[0]
    if focal is None:
        focal = 1.2 * max(W, H)          # ~ 45 deg fov heuristic; BA refines geometry
    K = np.array([[focal, 0, W / 2.0], [0, focal, H / 2.0], [0, 0, 1.0]], np.float64)

    # --- match pairs (Metal matmul) ---
    matches = {}
    n = len(paths)
    todo = _pairs_to_match(n, window, kf_stride)
    for (i, j) in todo:
        pairs = matching.match(features[i][2], features[j][2], ratio=ratio)
        if len(pairs) >= 20:
            matches[(i, j)] = pairs
    if verbose:
        print(f"[metal-sfm] matched {len(todo)} candidate pairs -> "
              f"{len(matches)} with >=20 matches")

    # --- incremental reconstruction + bundle adjustment (Metal) ---
    # BA must fire often enough to keep the map accurate as it grows, or drift
    # keeps continuation frames just under the PnP-inlier bar and the chain
    # dies early. Cap the per-BA camera work but keep the interval small.
    ba_every = min(12, max(6, n // 40))
    rec = reconstruct(features, matches, K, ba_every=ba_every, verbose=verbose)

    # --- convert to metalsplat cameras + point cloud ---
    cameras = []
    for idx in sorted(rec.R.keys()):
        Wi, Hi = sizes[idx]
        cameras.append(Camera(
            R=mx.array(rec.R[idx].astype(np.float32)),
            t=mx.array(rec.t[idx].astype(np.float32)),
            fx=float(K[0, 0]), fy=float(K[1, 1]),
            cx=float(K[0, 2]), cy=float(K[1, 2]),
            width=Wi, height=Hi,
            image=mx.array(images[idx]), name=os.path.basename(paths[idx])))

    tids = list(rec.points.keys())
    xyz = np.array([rec.points[t] for t in tids], np.float32) if tids else np.zeros((0, 3), np.float32)
    rgb = np.array([rec.colors.get(t, [0.5, 0.5, 0.5]) for t in tids], np.float32)
    return cameras, xyz, rgb


def save_scene(path: str, cameras, xyz, rgb):
    """Save a reconstructed scene (poses + intrinsics + points) as .npz."""
    np.savez(
        path,
        R=np.stack([np.asarray(c.R) for c in cameras]),
        t=np.stack([np.asarray(c.t) for c in cameras]),
        intr=np.array([[c.fx, c.fy, c.cx, c.cy, c.width, c.height] for c in cameras], np.float32),
        names=np.array([c.name for c in cameras]),
        xyz=xyz, rgb=rgb)


def load_scene(path: str, image_dir: str | None = None, max_dim: int = 1024):
    """Load an .npz scene back into metalsplat cameras + points."""
    d = np.load(path, allow_pickle=True)
    cameras = []
    for i in range(len(d["R"])):
        fx, fy, cx, cy, w, h = d["intr"][i]
        fx, fy, cx, cy, w, h = float(fx), float(fy), float(cx), float(cy), int(w), int(h)
        img = None
        if image_dir is not None:
            p = os.path.join(image_dir, str(d["names"][i]))
            if os.path.exists(p):
                rgb = _load(p, max_dim)[0]
                img = mx.array(rgb)
                # images are (re)loaded at a different resolution than the SfM run;
                # rescale intrinsics + size to match so render and GT images align
                ih, iw = rgb.shape[0], rgb.shape[1]
                sx, sy = iw / w, ih / h
                fx, cx, w = fx * sx, cx * sx, iw
                fy, cy, h = fy * sy, cy * sy, ih
        cameras.append(Camera(
            R=mx.array(d["R"][i]), t=mx.array(d["t"][i]),
            fx=fx, fy=fy, cx=cx, cy=cy,
            width=int(w), height=int(h), image=img, name=str(d["names"][i])))
    return cameras, d["xyz"], d["rgb"]
