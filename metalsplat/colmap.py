"""COLMAP Structure-from-Motion: run it on an image folder and parse its output.

`run_sfm` shells out to the `colmap` CLI (install: `brew install colmap`) to turn a
folder of images into camera poses + a sparse point cloud. `read_model` parses the
resulting TEXT model into metalsplat `Camera`s and an init point cloud.

COLMAP's convention matches ours: R,t are world-to-camera, camera looks down +Z.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

from .camera import Camera


def have_colmap() -> bool:
    return shutil.which("colmap") is not None


def run_sfm(image_dir: str, work_dir: str, matcher: str = "exhaustive") -> str:
    """Run COLMAP feature extraction + matching + mapping.

    Returns the path to the sparse TEXT model directory.
    """
    if not have_colmap():
        raise RuntimeError(
            "colmap not found on PATH. Install with `brew install colmap`.")
    os.makedirs(work_dir, exist_ok=True)
    db = os.path.join(work_dir, "database.db")
    sparse = os.path.join(work_dir, "sparse")
    os.makedirs(sparse, exist_ok=True)

    def run(args):
        print("  $ colmap", " ".join(args))
        subprocess.run(["colmap"] + args, check=True)

    run(["feature_extractor", "--database_path", db,
         "--image_path", image_dir,
         "--ImageReader.single_camera", "1",
         "--SiftExtraction.use_gpu", "1"])
    run([f"{matcher}_matcher", "--database_path", db,
         "--SiftMatching.use_gpu", "1"])
    run(["mapper", "--database_path", db, "--image_path", image_dir,
         "--output_path", sparse])

    model0 = os.path.join(sparse, "0")
    text_dir = os.path.join(work_dir, "sparse_text")
    os.makedirs(text_dir, exist_ok=True)
    run(["model_converter", "--input_path", model0,
         "--output_path", text_dir, "--output_type", "TXT"])
    return text_dir


def _qvec_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def read_model(text_dir: str, image_dir: str | None = None, downscale: int = 1):
    """Parse a COLMAP TEXT model -> (list[Camera], points_xyz, points_rgb)."""
    from PIL import Image

    intr = {}
    with open(os.path.join(text_dir, "cameras.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            e = line.split()
            cam_id = int(e[0]); model = e[1]
            w, h = int(e[2]), int(e[3])
            p = list(map(float, e[4:]))
            if model in ("PINHOLE",):
                fx, fy, cx, cy = p[0], p[1], p[2], p[3]
            elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
                fx = fy = p[0]; cx, cy = p[1], p[2]
            else:
                fx = fy = p[0]; cx, cy = w / 2, h / 2
            intr[cam_id] = (w, h, fx, fy, cx, cy)

    cameras = []
    with open(os.path.join(text_dir, "images.txt")) as f:
        lines = [l for l in f if not l.startswith("#")]
    # images.txt: two lines per image (pose line, then points line)
    for i in range(0, len(lines), 2):
        e = lines[i].split()
        if len(e) < 10:
            continue
        qvec = np.array(list(map(float, e[1:5])), np.float32)
        tvec = np.array(list(map(float, e[5:8])), np.float32)
        cam_id = int(e[8]); name = e[9]
        R = _qvec_to_rot(qvec)
        w, h, fx, fy, cx, cy = intr[cam_id]
        img = None
        if image_dir is not None:
            path = os.path.join(image_dir, name)
            if os.path.exists(path):
                im = Image.open(path).convert("RGB")
                if downscale > 1:
                    im = im.resize((im.width // downscale, im.height // downscale),
                                   Image.LANCZOS)
                img = np.asarray(im, np.float32) / 255.0
        s = 1.0 / downscale
        cameras.append(Camera(
            R=_mx(R), t=_mx(tvec),
            fx=fx * s, fy=fy * s, cx=cx * s, cy=cy * s,
            width=int(w * s), height=int(h * s),
            image=_mx(img) if img is not None else None, name=name))

    xyz, rgb = _read_points(os.path.join(text_dir, "points3D.txt"))
    return cameras, xyz, rgb


def _read_points(path: str):
    xs, cs = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            e = line.split()
            xs.append([float(e[1]), float(e[2]), float(e[3])])
            cs.append([float(e[4]), float(e[5]), float(e[6])])
    xyz = np.array(xs, np.float32) if xs else np.zeros((0, 3), np.float32)
    rgb = np.array(cs, np.float32) / 255.0 if cs else None
    return xyz, rgb


def scene_extent(cameras) -> float:
    """Radius of the camera cloud — used to scale LRs and densification."""
    import mlx.core as mx
    centers = np.stack([np.asarray(c.position) for c in cameras], 0)
    center = centers.mean(0)
    return float(np.linalg.norm(centers - center, axis=1).max()) * 1.1


def _mx(a):
    import mlx.core as mx
    return mx.array(np.asarray(a, np.float32))
