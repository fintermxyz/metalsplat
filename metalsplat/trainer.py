"""3D Gaussian Splatting training loop (MLX / Metal).

render -> photometric loss -> Adam step, with adaptive density control
(clone / split / prune) and an SH-degree curriculum. All heavy math runs on the
GPU via MLX; densification bookkeeping is plain array surgery.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from .camera import Camera
from .gaussians import GaussianModel
from .losses import photometric_loss
from .optimizer import MultiAdam
from . import rasterizer as R


@dataclass
class TrainConfig:
    iterations: int = 3000
    lambda_ssim: float = 0.2
    extent: float = 1.0                      # scene radius, scales LRs & thresholds
    # learning rates (position LR is scaled by extent)
    lr_means: float = 0.00016
    lr_scales: float = 0.005
    lr_quats: float = 0.001
    lr_opacities: float = 0.05
    lr_sh: float = 0.0025
    # SH curriculum
    sh_increase_interval: int = 1000
    # densification
    densify: bool = True
    densify_from: int = 500
    densify_until: int = 15000
    densify_interval: int = 100
    grad_threshold: float = 0.0002
    percent_dense: float = 0.01
    min_opacity: float = 0.005
    opacity_reset_interval: int = 3000
    max_gaussians: int = 800_000
    # logging
    log_interval: int = 50
    bg_color: tuple = (0.0, 0.0, 0.0)


@dataclass
class TrainState:
    grad_accum: mx.array = None    # (N,) accumulated positional grad norm
    denom: mx.array = None         # (N,) count for averaging
    max_radii: mx.array = None     # (N,) max screen radius seen


class Trainer:
    def __init__(self, model: GaussianModel, cfg: TrainConfig):
        self.g = model
        self.cfg = cfg
        self.bg = mx.array(np.array(cfg.bg_color, np.float32))
        self.opt = MultiAdam({
            "means": cfg.lr_means * cfg.extent,
            "scales": cfg.lr_scales,
            "quats": cfg.lr_quats,
            "opacities": cfg.lr_opacities,
            "sh": cfg.lr_sh,
        })
        self.opt.init_state(model.params())
        n = model.count
        self.st = TrainState(
            grad_accum=mx.zeros((n,)),
            denom=mx.zeros((n,)),
            max_radii=mx.zeros((n,)),
        )

    def train(self, cameras: list[Camera], progress=True):
        cfg = self.cfg
        n_cams = len(cameras)
        rng = np.random.default_rng(0)
        t0 = time.time()
        for it in range(1, cfg.iterations + 1):
            cam = cameras[int(rng.integers(n_cams))]
            params = self.g.params()
            deg = self.g.active_sh_degree

            def loss_fn(p):
                out = R.render(p["means"], p["scales"], p["quats"], p["opacities"],
                               p["sh"], cam, sh_degree=deg, bg=self.bg)
                return photometric_loss(out.image, cam.image, cfg.lambda_ssim)

            loss, grads = mx.value_and_grad(loss_fn)(params)
            new_params = self.opt.step(params, grads)
            self.g.update(new_params)

            # densification statistics (positional gradient magnitude proxy)
            if cfg.densify and it < cfg.densify_until:
                gpos = mx.linalg.norm(grads["means"], axis=-1)
                self.st.grad_accum = self.st.grad_accum + gpos
                self.st.denom = self.st.denom + 1.0

            mx.eval(self.g.params(), self.st.grad_accum)

            # SH curriculum
            if it % cfg.sh_increase_interval == 0:
                self.g.oneup_sh_degree()

            # adaptive density control
            if (cfg.densify and cfg.densify_from <= it <= cfg.densify_until
                    and it % cfg.densify_interval == 0):
                self._densify_and_prune()

            if cfg.densify and it % cfg.opacity_reset_interval == 0:
                self._reset_opacity()

            if progress and (it % cfg.log_interval == 0 or it == 1):
                dt = time.time() - t0
                ips = it / dt
                print(f"  iter {it:6d}/{cfg.iterations}  loss={float(loss):.5f}  "
                      f"N={self.g.count:>7d}  {ips:5.1f} it/s")
        return self.g

    # -- adaptive density control ----------------------------------------
    def _densify_and_prune(self):
        cfg = self.cfg
        g = self.g
        eps = 1e-12
        grad = self.st.grad_accum / mx.maximum(self.st.denom, 1.0)   # (N,)
        grad = mx.array(grad)
        scale = g.scaling()                                          # (N,3)
        max_scale = mx.max(scale, axis=1)                            # (N,)
        world_thr = cfg.percent_dense * cfg.extent

        selected = grad > cfg.grad_threshold
        big = max_scale > world_thr
        small = ~big

        clone_mask = selected & small
        split_mask = selected & big

        new_params = {k: [v] for k, v in g.params().items()}
        counts_new = 0

        # -- clone: copy small high-gradient gaussians verbatim
        if bool(mx.any(clone_mask)):
            idx = mx.array(np.where(np.asarray(clone_mask))[0])
            for k in new_params:
                new_params[k].append(g.params()[k][idx])
            counts_new += int(idx.shape[0])

        # -- split: replace large high-gradient gaussians with 2 smaller samples
        split_idx = np.where(np.asarray(split_mask))[0]
        keep_mask = np.ones(g.count, dtype=bool)
        if split_idx.size > 0:
            si = mx.array(split_idx)
            p = g.params()
            means = np.asarray(p["means"][si])
            scales_lin = np.asarray(scale[si])
            quats = np.asarray(g.normalized_quats()[si])
            rng = np.random.default_rng(int(self.opt.t))
            new_means = []
            for _ in range(2):
                samp = rng.normal(size=means.shape).astype(np.float32) * scales_lin
                # rotate sample offset into world frame
                Rm = _quats_to_np_rot(quats)
                offs = np.einsum("nij,nj->ni", Rm, samp)
                new_means.append(means + offs)
            new_means = np.concatenate(new_means, axis=0)
            new_scales = np.log(np.concatenate([scales_lin, scales_lin], 0) / 1.6)
            rep = lambda a: mx.array(np.concatenate([a, a], 0))
            new_params["means"].append(mx.array(new_means))
            new_params["scales"].append(mx.array(new_scales.astype(np.float32)))
            new_params["quats"].append(rep(quats))
            new_params["opacities"].append(rep(np.asarray(p["opacities"][si])))
            new_params["sh"].append(rep(np.asarray(p["sh"][si])))
            counts_new += 2 * split_idx.size
            keep_mask[split_idx] = False  # original large ones are consumed

        # assemble concatenated params
        cat = {k: mx.concatenate(v, axis=0) for k, v in new_params.items()}
        # grow optimizer moment rows for the appended gaussians
        for k in cat:
            self.opt.append_rows(k, counts_new)

        # -- prune: low opacity or over-large footprint, plus consumed originals
        g.update(cat)
        keep = np.concatenate([keep_mask, np.ones(counts_new, dtype=bool)])
        opacity = np.asarray(g.opacity()[:, 0])
        big_world = np.asarray(mx.max(g.scaling(), axis=1)) > 0.1 * cfg.extent
        prune = (opacity < cfg.min_opacity) | big_world
        keep = keep & (~prune)
        if g.count > cfg.max_gaussians:
            # over budget: keep the highest-opacity gaussians
            order = np.argsort(-np.asarray(g.opacity()[:, 0]))
            over = np.zeros(g.count, dtype=bool)
            over[order[: cfg.max_gaussians]] = True
            keep = keep & over

        keep_idx = mx.array(np.where(keep)[0])
        pruned = {k: v[keep_idx] for k, v in g.params().items()}
        g.update(pruned)
        for k in pruned:
            self.opt.keep_rows(k, keep_idx)

        # reset densification stats to new size
        n = g.count
        self.st.grad_accum = mx.zeros((n,))
        self.st.denom = mx.zeros((n,))
        self.st.max_radii = mx.zeros((n,))
        mx.eval(g.params())

    def _reset_opacity(self):
        g = self.g
        from .gaussians import _inverse_sigmoid
        cur = g.opacity()
        capped = mx.minimum(cur, 0.1)
        # invert sigmoid to logit space
        new_logit = mx.log(capped / (1 - capped + 1e-8) + 1e-8)
        p = g.params()
        p["opacities"] = new_logit
        g.update(p)
        self.opt.reset_key("opacities", new_logit)


def _quats_to_np_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.zeros((q.shape[0], 3, 3), np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R
