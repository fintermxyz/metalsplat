"""Reconstruction losses (MLX): L1 + D-SSIM, the standard 3DGS objective."""

from __future__ import annotations

import mlx.core as mx


def l1_loss(pred: mx.array, gt: mx.array) -> mx.array:
    return mx.mean(mx.abs(pred - gt))


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> mx.array:
    coords = mx.arange(size) - (size - 1) / 2.0
    g = mx.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / mx.sum(g)
    w = g[:, None] * g[None, :]          # (size,size)
    return w


def ssim(pred: mx.array, gt: mx.array, window: int = 11) -> mx.array:
    """Structural similarity over an (H,W,3) image pair. Returns mean SSIM."""
    # to (1, H, W, C) for mx.conv2d with per-channel groups
    p = pred[None]
    g = gt[None]
    C = p.shape[-1]
    win = _gaussian_window(window)                       # (k,k)
    # weight shape for conv2d: (out_ch, kh, kw, in_ch/groups) with groups=C
    w = mx.broadcast_to(win[None, :, :, None], (C, window, window, 1))
    pad = window // 2

    def filt(x):
        return mx.conv2d(x, w, padding=pad, groups=C)

    mu_p = filt(p)
    mu_g = filt(g)
    mu_p2, mu_g2, mu_pg = mu_p * mu_p, mu_g * mu_g, mu_p * mu_g
    sig_p = filt(p * p) - mu_p2
    sig_g = filt(g * g) - mu_g2
    sig_pg = filt(p * g) - mu_pg

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2 * mu_pg + c1) * (2 * sig_pg + c2)
    den = (mu_p2 + mu_g2 + c1) * (sig_p + sig_g + c2)
    return mx.mean(num / den)


def photometric_loss(pred: mx.array, gt: mx.array, lambda_ssim: float = 0.2) -> mx.array:
    l1 = l1_loss(pred, gt)
    if lambda_ssim <= 0:
        return l1
    dssim = 1.0 - ssim(pred, gt)
    return (1.0 - lambda_ssim) * l1 + lambda_ssim * dssim
