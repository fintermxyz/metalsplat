"""Per-parameter-group Adam with row add/remove for adaptive densification.

MLX ships optimizers, but 3DGS needs (a) a different learning rate per group and
(b) the ability to add/prune Gaussians mid-training, which means growing/shrinking
the Adam moment buffers in lock-step with the parameters. A small hand-rolled Adam
keeps that surgery explicit and correct.
"""

from __future__ import annotations

import mlx.core as mx


class MultiAdam:
    def __init__(self, lrs: dict[str, float], betas=(0.9, 0.999), eps=1e-15):
        self.lrs = dict(lrs)
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m: dict[str, mx.array] = {}
        self.v: dict[str, mx.array] = {}

    def init_state(self, params: dict[str, mx.array]):
        for k, p in params.items():
            self.m[k] = mx.zeros_like(p)
            self.v[k] = mx.zeros_like(p)

    def step(self, params: dict[str, mx.array], grads: dict[str, mx.array]) -> dict[str, mx.array]:
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        out = {}
        for k, p in params.items():
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mhat = self.m[k] / bc1
            vhat = self.v[k] / bc2
            out[k] = p - self.lrs[k] * mhat / (mx.sqrt(vhat) + self.eps)
        return out

    # -- densification surgery -------------------------------------------
    def append_rows(self, key: str, n_new: int):
        """Zero-init moment rows for `n_new` freshly added Gaussians."""
        shape = (n_new,) + self.m[key].shape[1:]
        self.m[key] = mx.concatenate([self.m[key], mx.zeros(shape)], axis=0)
        self.v[key] = mx.concatenate([self.v[key], mx.zeros(shape)], axis=0)

    def keep_rows(self, key: str, idx: mx.array):
        """Prune moment rows to an integer keep-index array."""
        self.m[key] = self.m[key][idx]
        self.v[key] = self.v[key][idx]

    def reset_key(self, key: str, param: mx.array):
        self.m[key] = mx.zeros_like(param)
        self.v[key] = mx.zeros_like(param)
