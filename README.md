# metalsplat

Metal-accelerated **3D Gaussian Splatting** training pipeline for Apple Silicon,
built on [MLX](https://github.com/ml-explore/mlx). Turns a folder of photos into a
trained splat model you can view in the browser.

```
images ──▶ COLMAP (SfM) ──▶ train on Metal ──▶ export .ply / .splat ──▶ web viewer
          camera poses      MLX autodiff +                             (metalsplat-viewer)
          + point cloud      custom Metal kernel
```

Everything numeric runs on the GPU: MLX dispatches all array ops to Metal and
provides **autodiff on Metal**, so the training gradients are computed on-device.
The hot preview/export render path is a **hand-written Metal compute kernel**
(`mx.fast.metal_kernel`) that is ~50× faster than the array path.

## Install

```bash
cd metalsplat
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -e .
# for the images→poses stage only:
brew install colmap
```

Requires Apple Silicon + macOS, Python ≥ 3.10, MLX ≥ 0.20.

## Quick start — no data needed

```bash
metalsplat demo --out out_demo --iters 1500
```

Builds a synthetic scene, renders ground-truth views, trains a fresh model to
reconstruct them, and writes `out_demo/model.ply`, `out_demo/model.splat`, and
before/after PNGs. Load `model.splat` in **metalsplat-viewer**.

## Full pipeline from your own photos

```bash
# 1. structure-from-motion: photos -> camera poses + sparse points
metalsplat sfm  ./my_photos  --out ./scene

# 2. train gaussians on the reconstructed scene
metalsplat train --data ./scene --images ./my_photos --out ./result --iters 7000

# 3. (optional) fast Metal preview render of the result
metalsplat render ./result/model.ply --out preview.png --eye 0 0 -3

# 4. export for the web viewer (train already writes model.splat)
metalsplat export ./result/model.ply --splat ./result/model.splat
```

Then open `metalsplat-viewer` and drag in `result/model.splat`.

## How it works

| Module | Role |
|---|---|
| `gaussians.py`   | trainable Gaussian set (means, log-scale, quats, logit-opacity, SH) |
| `rasterizer.py`  | **differentiable** EWA rasterizer in pure MLX ops → autodiff on Metal |
| `metal_kernels.py` | hand-written Metal blend kernel for fast, non-differentiable rendering |
| `losses.py`      | L1 + D-SSIM photometric loss |
| `optimizer.py`   | per-group Adam with row add/remove for densification |
| `trainer.py`     | training loop + adaptive density control (clone / split / prune) |
| `colmap.py`      | run COLMAP + parse its cameras/points |
| `io.py`          | read/write `.ply` (INRIA/SuperSplat layout) and `.splat` (viewer) |
| `cli.py`         | `demo · sfm · train · render · export · info` |

### The differentiable rasterizer
For each Gaussian: transform to camera space, project to screen, build the 3D
covariance from scale+rotation, project it to a 2D covariance (EWA), invert to a
conic, depth-sort front-to-back, then alpha-composite with an **exclusive
cumulative-product transmittance scan**. Because it is all MLX array ops,
`mx.grad` differentiates the whole render and the optimizer updates every
Gaussian parameter. The pixel loop is chunked to bound memory.

## Notes & roadmap
- The differentiable path is global (every splat touches every pixel); it is
  correct and fully differentiable but scales as `O(pixels · splats)`. A tiled
  custom-Metal backward kernel is the next step for large scenes.
- Densification uses world-space positional gradient as the split/clone signal
  (a proxy for the screen-space gradient used in the reference implementation).
- `.splat` layout (shared with the viewer): 32 bytes/gaussian —
  `pos f32[3] · scale f32[3] · rgba u8[4] · quat u8[4]`.
