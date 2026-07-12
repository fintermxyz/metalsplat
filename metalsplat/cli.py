"""metalsplat command line — the full pipeline.

    metalsplat demo   [--out DIR]                 synthetic scene, no data needed
    metalsplat sfm    IMAGES  --out DIR           images -> COLMAP cameras+points
    metalsplat train  --data DIR  --out DIR       train Gaussians on a COLMAP scene
    metalsplat render MODEL.ply  --out img.png    fast Metal preview render
    metalsplat export MODEL.ply  --splat OUT      convert .ply -> .splat (viewer)
    metalsplat info   MODEL.ply                   print stats
"""

from __future__ import annotations

import argparse
import os

import mlx.core as mx
import numpy as np


def _train(model, cameras, cfg, out_dir):
    from .trainer import Trainer
    os.makedirs(out_dir, exist_ok=True)
    tr = Trainer(model, cfg)
    tr.train(cameras)
    return tr.g


def cmd_demo(args):
    from . import scene
    from .gaussians import GaussianModel
    from .trainer import TrainConfig
    from . import io, metal_kernels as MK

    out = args.out
    os.makedirs(out, exist_ok=True)
    print("[1/4] building synthetic scene + rendering ground-truth views")
    gt = scene.synthetic_scene(n=args.gt_points)
    cams = scene.ring_cameras(n=args.views, width=args.res, height=args.res)
    scene.render_ground_truth(gt, cams)
    scene.save_image(cams[0].image, os.path.join(out, "gt_view0.png"))

    print(f"[2/4] training  ({args.iters} iters, {len(cams)} views, {args.res}px)")
    init_n = max(args.gt_points, 2000)
    xyz = (np.random.default_rng(1).random((init_n, 3), np.float32) - 0.5) * 1.4
    rgb = np.random.default_rng(2).random((init_n, 3), np.float32)
    model = GaussianModel.from_points(xyz, rgb, sh_degree=0, init_scale=0.06)
    cfg = TrainConfig(iterations=args.iters, extent=1.0, densify=args.densify,
                      densify_until=int(args.iters * 0.7),
                      opacity_reset_interval=max(args.iters + 1, 3000),
                      lambda_ssim=0.2)
    model = _train(model, cams, cfg, out)

    print("[3/4] rendering trained preview (Metal kernel)")
    img = MK.render_metal(model, cams[0], sh_degree=0)
    scene.save_image(img, os.path.join(out, "trained_view0.png"))

    print("[4/4] exporting .ply + .splat")
    io.write_ply(model, os.path.join(out, "model.ply"))
    io.write_splat(model, os.path.join(out, "model.splat"))
    print(f"done -> {out}  ({model.count} gaussians)")
    print(f"  view it: open the metalsplat-viewer and load {out}/model.splat")


def cmd_sfm(args):
    os.makedirs(args.out, exist_ok=True)
    if args.backend == "metal":
        from .sfm.pipeline import run_metal_sfm, save_scene
        from . import io
        cams, xyz, rgb = run_metal_sfm(args.images, focal=args.focal,
                                       max_dim=args.max_dim, window=args.window,
                                       ratio=args.ratio)
        save_scene(os.path.join(args.out, "scene.npz"), cams, xyz, rgb)
        # also drop a sparse point cloud ply for inspection
        _save_points_ply(os.path.join(args.out, "points.ply"), xyz, rgb)
        print(f"metal SfM: {len(cams)} cameras, {len(xyz)} points -> {args.out}/scene.npz")
    else:
        from . import colmap
        text_dir = colmap.run_sfm(args.images, args.out, matcher=args.matcher)
        print("sparse model (TEXT):", text_dir)


def _save_points_ply(path, xyz, rgb):
    import numpy as np
    n = len(xyz)
    col = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for i in range(n):
            f.write(f"{xyz[i,0]} {xyz[i,1]} {xyz[i,2]} {col[i,0]} {col[i,1]} {col[i,2]}\n")


def cmd_train(args):
    from . import colmap, io
    from .gaussians import GaussianModel
    from .trainer import TrainConfig

    # auto-detect scene source: metal SfM (scene.npz) or COLMAP sparse model
    scene_npz = os.path.join(args.data, "scene.npz")
    if os.path.exists(scene_npz):
        from .sfm.pipeline import load_scene
        cams, xyz, rgb = load_scene(scene_npz, image_dir=args.images,
                                    max_dim=1024 // max(1, args.downscale))
        print(f"loaded metal-SfM scene: {len(cams)} cameras, {xyz.shape[0]} points")
    else:
        text_dir = args.data
        if os.path.isdir(os.path.join(text_dir, "sparse_text")):
            text_dir = os.path.join(text_dir, "sparse_text")
        cams, xyz, rgb = colmap.read_model(text_dir, image_dir=args.images,
                                           downscale=args.downscale)
    if len(cams) == 0:
        raise SystemExit("no cameras parsed from scene")
    extent = colmap.scene_extent(cams)
    print(f"loaded {len(cams)} cameras, {xyz.shape[0]} points, extent={extent:.3f}")
    if xyz.shape[0] < 10:
        xyz = (np.random.default_rng(0).random((10000, 3), np.float32) - 0.5) * extent
        rgb = np.random.default_rng(1).random((10000, 3), np.float32)
    model = GaussianModel.from_points(xyz, rgb, sh_degree=args.sh_degree)
    cfg = TrainConfig(iterations=args.iters, extent=extent, densify=not args.no_densify)
    os.makedirs(args.out, exist_ok=True)
    model = _train(model, cams, cfg, args.out)
    io.write_ply(model, os.path.join(args.out, "model.ply"))
    io.write_splat(model, os.path.join(args.out, "model.splat"))
    print(f"saved model.ply + model.splat -> {args.out}  ({model.count} gaussians)")


def cmd_render(args):
    from . import io, metal_kernels as MK, scene
    from .camera import Camera
    model = io.read_ply(args.model)
    cam = Camera.look_at(np.array(args.eye, np.float32), args.target, [0, -1, 0],
                         args.res, args.res, args.fov)
    img = MK.render_metal(model, cam, sh_degree=model.active_sh_degree)
    scene.save_image(img, args.out)
    print("wrote", args.out)


def cmd_export(args):
    from . import io
    model = io.read_ply(args.model)
    io.write_splat(model, args.splat)
    print(f"wrote {args.splat}  ({model.count} gaussians, {os.path.getsize(args.splat)//1024} KB)")


def cmd_info(args):
    from . import io
    m = io.read_ply(args.model)
    scale = np.asarray(mx.exp(m.scales))
    op = np.asarray(mx.sigmoid(m.opacities))
    print(f"file      : {args.model}")
    print(f"gaussians : {m.count}")
    print(f"sh coeffs : {m.sh.shape[1]} (active degree {m.active_sh_degree})")
    print(f"scale     : mean={scale.mean():.4f} max={scale.max():.4f}")
    print(f"opacity   : mean={op.mean():.3f}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="metalsplat", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="synthetic end-to-end demo (no data needed)")
    d.add_argument("--out", default="out_demo")
    d.add_argument("--iters", type=int, default=1500)
    d.add_argument("--views", type=int, default=24)
    d.add_argument("--res", type=int, default=160)
    d.add_argument("--gt-points", type=int, default=1500)
    d.add_argument("--densify", action="store_true", default=True)
    d.set_defaults(func=cmd_demo)

    s = sub.add_parser("sfm", help="structure-from-motion on an image folder")
    s.add_argument("images")
    s.add_argument("--out", required=True)
    s.add_argument("--backend", choices=["metal", "colmap"], default="metal",
                   help="metal = SuperPoint+MLX SfM (default); colmap = external COLMAP")
    s.add_argument("--focal", type=float, default=None,
                   help="focal length in px (default: estimated from image size)")
    s.add_argument("--max-dim", type=int, default=1024, help="downscale images to this max dimension")
    s.add_argument("--window", type=int, default=None,
                   help="sequential match window for ordered/video captures (e.g. 10); "
                        "omit for exhaustive all-pairs matching")
    s.add_argument("--ratio", type=float, default=0.85, help="Lowe ratio-test threshold")
    s.add_argument("--matcher", default="exhaustive", help="COLMAP matcher (colmap backend)")
    s.set_defaults(func=cmd_sfm)

    t = sub.add_parser("train", help="train on a COLMAP scene")
    t.add_argument("--data", required=True, help="COLMAP work dir or sparse_text dir")
    t.add_argument("--images", required=True, help="image folder")
    t.add_argument("--out", default="out_train")
    t.add_argument("--iters", type=int, default=7000)
    t.add_argument("--downscale", type=int, default=2)
    t.add_argument("--sh-degree", type=int, default=3)
    t.add_argument("--no-densify", action="store_true")
    t.set_defaults(func=cmd_train)

    r = sub.add_parser("render", help="Metal preview render of a .ply")
    r.add_argument("model")
    r.add_argument("--out", default="render.png")
    r.add_argument("--res", type=int, default=800)
    r.add_argument("--fov", type=float, default=0.9)
    r.add_argument("--eye", type=float, nargs=3, default=[0, 0, -3])
    r.add_argument("--target", type=float, nargs=3, default=[0, 0, 0])
    r.set_defaults(func=cmd_render)

    e = sub.add_parser("export", help="convert .ply -> .splat for the web viewer")
    e.add_argument("model")
    e.add_argument("--splat", required=True)
    e.set_defaults(func=cmd_export)

    i = sub.add_parser("info", help="print model stats")
    i.add_argument("model")
    i.set_defaults(func=cmd_info)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
