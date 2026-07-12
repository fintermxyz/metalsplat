import time, numpy as np
from metalsplat.sfm.pipeline import run_metal_sfm, save_scene
from metalsplat.cli import _save_points_ply

t0 = time.time()
cams, xyz, rgb = run_metal_sfm(
    "/Users/williammarch/Desktop/day3-pictures3",
    focal=950, max_dim=1280,
    window=8, kf_stride=12,      # sequential window + sparse loop-closure
    ratio=0.9, max_keypoints=2048,
    verbose=True,
)
save_scene("/Users/williammarch/Desktop/day3_full_recon/scene.npz", cams, xyz, rgb)
_save_points_ply("/Users/williammarch/Desktop/day3_full_recon/points.ply", xyz, rgb)
print(f"\nDONE in {(time.time()-t0)/60:.1f} min: {len(cams)} cameras, {len(xyz)} points")
