"""Read/write Gaussian splats.

  * .ply   — INRIA 3DGS layout (compatible with SuperSplat, gsplat, etc.)
  * .splat — compact 32-byte-per-gaussian layout for the WebGL viewer:
                pos    float32[3]
                scale  float32[3]   (linear)
                rgba   uint8[4]     (color + opacity)
                rot    uint8[4]     (quaternion w,x,y,z: (q/|q|)*128+128)

The .splat convention here is shared verbatim with metalsplat-viewer.
"""

from __future__ import annotations

import numpy as np

from .gaussians import GaussianModel
from . import sh as _sh


# --------------------------------------------------------------------------- ply
def write_ply(model: GaussianModel, path: str):
    import mlx.core as mx

    n = model.count
    xyz = np.asarray(model.means, dtype=np.float32)
    normals = np.zeros((n, 3), np.float32)
    sh = np.asarray(model.sh, dtype=np.float32)          # (N,K,3)
    K = sh.shape[1]
    f_dc = sh[:, 0, :]                                    # (N,3)
    f_rest = sh[:, 1:, :].reshape(n, -1) if K > 1 else np.zeros((n, 0), np.float32)
    opacity = np.asarray(model.opacities, np.float32)     # logit (N,1)
    scale = np.asarray(model.scales, np.float32)          # log  (N,3)
    rot = np.asarray(model.quats, np.float32)             # (N,4)

    props = ["x", "y", "z", "nx", "ny", "nz"]
    props += ["f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(f_rest.shape[1])]
    props += ["opacity", "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]

    data = np.concatenate(
        [xyz, normals, f_dc, f_rest, opacity, scale, rot], axis=1
    ).astype(np.float32)

    header = "ply\nformat binary_little_endian 1.0\n"
    header += f"element vertex {n}\n"
    header += "".join(f"property float {p}\n" for p in props)
    header += "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def read_ply(path: str, sh_degree: int = 3) -> GaussianModel:
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply", "not a ply file"
        fmt = f.readline().strip()
        n = 0
        props = []
        while True:
            line = f.readline().strip()
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            elif line.startswith(b"property"):
                props.append(line.split()[-1].decode())
            elif line == b"end_header":
                break
        count_props = len(props)
        if b"binary" in fmt:
            data = np.frombuffer(f.read(n * count_props * 4), np.float32).reshape(n, count_props)
        else:
            data = np.loadtxt(f, dtype=np.float32).reshape(n, count_props)

    col = {name: i for i, name in enumerate(props)}
    g = GaussianModel(sh_degree)
    import mlx.core as mx

    def take(names):
        return data[:, [col[nm] for nm in names]]

    g.means = mx.array(take(["x", "y", "z"]))
    g.opacities = mx.array(take(["opacity"]))
    g.scales = mx.array(take(["scale_0", "scale_1", "scale_2"]))
    g.quats = mx.array(take(["rot_0", "rot_1", "rot_2", "rot_3"]))
    rest_names = sorted([p for p in props if p.startswith("f_rest_")],
                        key=lambda s: int(s.split("_")[-1]))
    K = 1 + len(rest_names) // 3
    sh = np.zeros((n, K, 3), np.float32)
    sh[:, 0, :] = take(["f_dc_0", "f_dc_1", "f_dc_2"])
    if rest_names:
        sh[:, 1:, :] = take(rest_names).reshape(n, K - 1, 3)
    g.sh = mx.array(sh)
    g.active_sh_degree = min(sh_degree, int(round(K ** 0.5)) - 1)
    return g


# ------------------------------------------------------------------------- splat
def write_splat(model: GaussianModel, path: str):
    import mlx.core as mx

    n = model.count
    xyz = np.asarray(model.means, np.float32)
    scale = np.asarray(mx.exp(model.scales), np.float32)              # linear
    rgb = np.asarray(_sh.sh0_to_rgb(model.sh[:, 0, :]), np.float32)   # (N,3)
    opacity = np.asarray(mx.sigmoid(model.opacities)[:, 0], np.float32)
    quat = np.asarray(model.normalized_quats(), np.float32)

    color = np.clip(np.concatenate([rgb, opacity[:, None]], axis=1), 0, 1)
    color_u8 = (color * 255).round().astype(np.uint8)
    rot_u8 = np.clip(quat * 128 + 128, 0, 255).round().astype(np.uint8)

    buf = np.zeros((n, 32), np.uint8)
    buf[:, 0:12] = xyz.view(np.uint8).reshape(n, 12)
    buf[:, 12:24] = scale.view(np.uint8).reshape(n, 12)
    buf[:, 24:28] = color_u8
    buf[:, 28:32] = rot_u8

    # sort by descending scale-volume so the viewer's incremental sort starts sane
    order = np.argsort(-(scale.prod(axis=1)))
    buf = buf[order]
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def read_points_ply(path: str):
    """Read a plain point cloud (xyz [+ rgb]) — e.g. COLMAP's points3D export."""
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply"
        fmt = f.readline().strip()
        n, props = 0, []
        while True:
            line = f.readline().strip()
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            elif line.startswith(b"property"):
                props.append(line.split()[-1].decode())
            elif line == b"end_header":
                break
        col = {nm: i for i, nm in enumerate(props)}
        if b"binary" in fmt:
            # assume all float32 unless red/green/blue are uchar — handle common case
            raw = f.read()
            data = np.frombuffer(raw, np.float32).reshape(n, len(props))
        else:
            data = np.loadtxt(f).reshape(n, len(props))
    xyz = data[:, [col["x"], col["y"], col["z"]]].astype(np.float32)
    rgb = None
    if all(c in col for c in ("red", "green", "blue")):
        rgb = data[:, [col["red"], col["green"], col["blue"]]].astype(np.float32)
    return xyz, rgb
