"""Incremental Structure-from-Motion orchestration.

Ties the Metal-accelerated stages together: build feature tracks (union-find over
pairwise matches), initialise from the best two-view pair, then repeatedly register
the next-best image by PnP, triangulate new tracks, and refine with autodiff bundle
adjustment. The heavy compute (features, matching, BA) is on Metal; the track/graph
bookkeeping here is lightweight CPU code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import geometry as G
from . import bundle as BA


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


@dataclass
class Reconstruction:
    K: np.ndarray
    R: dict = field(default_factory=dict)          # img_id -> (3,3)
    t: dict = field(default_factory=dict)          # img_id -> (3,)
    points: dict = field(default_factory=dict)     # track_id -> (3,)
    colors: dict = field(default_factory=dict)     # track_id -> (3,)

    def registered(self):
        return set(self.R.keys())


def geometric_verification(features: dict, matches: dict, K: np.ndarray,
                           thresh_px: float = 2.0, min_inliers: int = 20,
                           verbose: bool = False) -> dict:
    """Filter each pair's matches to essential-matrix RANSAC inliers.

    Critical before track-building: a handful of outlier matches would otherwise
    chain unrelated features into giant inconsistent tracks that get discarded.
    """
    verified = {}
    for (i, j), pairs in matches.items():
        if len(pairs) < min_inliers:
            continue
        p1 = features[i][0][pairs[:, 0]]
        p2 = features[j][0][pairs[:, 1]]
        try:
            _, mask = G.ransac_essential(p1, p2, K, iters=500, thresh_px=thresh_px)
        except Exception:
            continue
        if mask.sum() >= min_inliers:
            verified[(i, j)] = pairs[mask]
    if verbose:
        kept = sum(len(v) for v in verified.values())
        total = sum(len(v) for v in matches.values())
        print(f"  geometric verification: {kept}/{total} matches kept, "
              f"{len(verified)}/{len(matches)} pairs")
    return verified


def build_tracks(features: dict, matches: dict):
    """Union-find over matched (img, feat) nodes -> tracks.

    Returns (tracks, node2track): tracks is list of dict{img_id: feat_idx}.
    Tracks with two features in the same image are discarded (inconsistent).
    """
    uf = _UnionFind()
    for (i, j), pairs in matches.items():
        for a, b in pairs:
            uf.union((i, int(a)), (j, int(b)))

    groups = {}
    for node in list(uf.parent.keys()):
        groups.setdefault(uf.find(node), {})
    tracks = []
    node2track = {}
    tmp = {}
    for node in uf.parent:
        root = uf.find(node)
        tmp.setdefault(root, []).append(node)
    for root, nodes in tmp.items():
        img_map = {}
        ok = True
        for (img, feat) in nodes:
            if img in img_map:            # same image twice -> inconsistent track
                ok = False
                break
            img_map[img] = feat
        if ok and len(img_map) >= 2:
            tid = len(tracks)
            tracks.append(img_map)
            for img, feat in img_map.items():
                node2track[(img, feat)] = tid
    return tracks, node2track


def _pair_score(matches):
    return {k: len(v) for k, v in matches.items()}


def _choose_init_pair(features, matches, K, kp, verbose=True,
                      min_matches=80, ransac_iters=300, max_candidates=150):
    """Pick the initial pair by baseline, not just overlap.

    The highest-match pair is usually two near-identical viewpoints (tiny
    baseline): its triangulated points have huge depth uncertainty, so every
    later PnP fails cheirality and the reconstruction stalls at 2 cameras.
    We instead score candidates by (inliers * clamped triangulation angle),
    which rewards a wide baseline, and evaluate a strided sample across the
    match-count range so both high- and moderate-overlap pairs are considered.
    """
    ranked = sorted(matches.items(), key=lambda kv: -len(kv[1]))
    ranked = [kv for kv in ranked if len(kv[1]) >= min_matches]
    if not ranked:
        ranked = sorted(matches.items(), key=lambda kv: -len(kv[1]))[:max_candidates]
    # stride so we sample wide- and narrow-overlap pairs, not just the densest
    if len(ranked) > max_candidates:
        step = len(ranked) / max_candidates
        ranked = [ranked[int(i * step)] for i in range(max_candidates)]

    best = None            # (score, i, j, E, mask, median_angle, n_inliers)
    for (i, j), pairs in ranked:
        p1 = np.array([kp(i, a) for a, _ in pairs], np.float32)
        p2 = np.array([kp(j, b) for _, b in pairs], np.float32)
        try:
            E, mask = G.ransac_essential(p1, p2, K, iters=ransac_iters, thresh_px=2.0)
        except Exception:
            continue
        if mask.sum() < 30:
            continue
        x1 = G.normalize_rays(p1[mask], K)
        x2 = G.normalize_rays(p2[mask], K)
        try:
            Rrel, trel = G.decompose_essential(E, x1, x2)
        except Exception:
            continue
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = np.hstack([Rrel, trel.reshape(3, 1)])
        X = G.triangulate(P1, P2, x1, x2)
        c2 = -Rrel.T @ trel
        v1, v2 = X, X - c2
        cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        med = float(np.median(ang))
        n = int(mask.sum())
        score = n * min(med, 10.0)       # reward inliers AND a wide baseline
        if best is None or score > best[0]:
            best = (score, i, j, E, mask, med, n)
    if best is None:
        # fall back to plain max-matches init
        (i0, j0) = max(matches, key=lambda k: len(matches[k]))
        pairs = matches[(i0, j0)]
        p1 = np.array([kp(i0, a) for a, _ in pairs], np.float32)
        p2 = np.array([kp(j0, b) for _, b in pairs], np.float32)
        E, mask = G.ransac_essential(p1, p2, K, iters=800, thresh_px=2.0)
        return i0, j0, E, mask, 0.0
    _, i0, j0, E, mask, med, n = best
    if verbose:
        print(f"  init pair ({i0},{j0}): {n} inliers, median parallax {med:.1f} deg")
    return i0, j0, E, mask, med


def reconstruct(features: dict, matches: dict, K: np.ndarray,
                ba_every: int = 6, min_tri_angle_deg: float = 1.5,
                min_pnp_inliers: int = 20, max_reproj_px: float = 4.0,
                verbose: bool = True) -> Reconstruction:
    # Note: BA runs periodically (ba_every) and once globally at the end. Frequent
    # interleaved BA can shift points enough that weak images register with a
    # false-consensus PnP pose; a larger ba_every + a strong final global BA is
    # more robust for typical small/medium captures.
    rec = Reconstruction(K=K)
    matches = geometric_verification(features, matches, K, verbose=verbose)
    tracks, node2track = build_tracks(features, matches)
    if verbose:
        print(f"  tracks: {len(tracks)}")

    # feature-index -> track for quick lookup
    def kp(img, feat):
        return features[img][0][feat]

    # --- initialise from a wide-baseline pair (not just the most matches) ---
    if not matches:
        raise RuntimeError("no matches to reconstruct from")
    i0, j0, E, mask, _ = _choose_init_pair(features, matches, K, kp, verbose=verbose)
    pairs = matches[(i0, j0)]
    p1 = np.array([kp(i0, a) for a, _ in pairs], np.float32)
    p2 = np.array([kp(j0, b) for _, b in pairs], np.float32)
    x1 = G.normalize_rays(p1[mask], K)
    x2 = G.normalize_rays(p2[mask], K)
    Rrel, trel = G.decompose_essential(E, x1, x2)
    rec.R[i0], rec.t[i0] = np.eye(3, dtype=np.float32), np.zeros(3, np.float32)
    rec.R[j0], rec.t[j0] = Rrel, trel

    _triangulate_tracks(rec, features, tracks, node2track, K, min_tri_angle_deg)
    if verbose:
        print(f"  initial points: {len(rec.points)}")

    # --- incrementally register remaining images ---
    all_imgs = set(features.keys())
    failed = set()
    since_ba = 0
    while True:
        cand = _best_next_image(rec, features, tracks, node2track, all_imgs,
                                skip=set(rec.R.keys()) | failed)
        if cand is None:
            break
        img, X3d, p2d, tids = cand
        Rc, tc, inl = G.pnp_ransac(X3d, p2d, K, iters=800, thresh_px=5.0)
        # reject weak registrations: they place a camera badly and inject bad
        # points that corrupt the global bundle adjustment. Use a low inlier
        # *ratio* (well-connected continuation frames legitimately share many
        # points but, before BA, only a fraction reproject tightly) plus an
        # absolute floor; periodic BA + point filtering clean up any slack.
        need = max(min_pnp_inliers, int(0.1 * len(X3d)))
        if Rc is None or inl.sum() < need:
            failed.add(img)        # retry later once more points exist
            if verbose:
                print(f"  - image {img} deferred ({0 if Rc is None else int(inl.sum())} "
                      f"PnP inliers < {need})")
            continue
        rec.R[img], rec.t[img] = Rc, tc
        if verbose:
            print(f"  + registered image {img}: {int(inl.sum())} PnP inliers")
        _triangulate_tracks(rec, features, tracks, node2track, K, min_tri_angle_deg)
        failed.clear()             # new points may unblock deferred images
        since_ba += 1
        if since_ba >= ba_every:
            _bundle(rec, features, tracks, node2track, K)
            _filter_points(rec, features, tracks, K, max_reproj_px)
            since_ba = 0

    # final global BA + outlier cleanup
    _bundle(rec, features, tracks, node2track, K, iters=400)
    _filter_points(rec, features, tracks, K, max_reproj_px)
    _bundle(rec, features, tracks, node2track, K, iters=200)
    _assign_colors(rec, features, tracks)
    if verbose:
        print(f"  final: {len(rec.R)} cameras, {len(rec.points)} points")
    return rec


def _triangulate_tracks(rec, features, tracks, node2track, K, min_angle_deg):
    reg = rec.registered()
    for tid, img_map in enumerate(tracks):
        if tid in rec.points:
            continue
        views = [(im, f) for im, f in img_map.items() if im in reg and rec.R[im] is not None]
        if len(views) < 2:
            continue
        (ia, fa), (ib, fb) = views[0], views[1]
        Pa = np.hstack([rec.R[ia], rec.t[ia].reshape(3, 1)])
        Pb = np.hstack([rec.R[ib], rec.t[ib].reshape(3, 1)])
        xa = G.normalize_rays(features[ia][0][fa][None], K)
        xb = G.normalize_rays(features[ib][0][fb][None], K)
        Xw = G.triangulate(Pa, Pb, xa, xb)[0]
        # cheirality + parallax check
        za = (rec.R[ia] @ Xw + rec.t[ia])[2]
        zb = (rec.R[ib] @ Xw + rec.t[ib])[2]
        if za <= 0 or zb <= 0:
            continue
        ca = -rec.R[ia].T @ rec.t[ia]
        cb = -rec.R[ib].T @ rec.t[ib]
        v1 = Xw - ca; v2 = Xw - cb
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if np.degrees(np.arccos(np.clip(cosang, -1, 1))) < min_angle_deg:
            continue
        rec.points[tid] = Xw.astype(np.float32)


def _best_next_image(rec, features, tracks, node2track, all_imgs, skip=frozenset()):
    best, best_n = None, 0
    for img in all_imgs:
        if img in skip:
            continue
        X3d, p2d, tids = [], [], []
        kpts = features[img][0]
        for feat in range(len(kpts)):
            tid = node2track.get((img, feat))
            if tid is not None and tid in rec.points:
                X3d.append(rec.points[tid]); p2d.append(kpts[feat]); tids.append(tid)
        if len(X3d) > best_n and len(X3d) >= 6:
            best_n = len(X3d)
            best = (img, np.array(X3d, np.float32), np.array(p2d, np.float32), tids)
    return best


def _collect_observations(rec, features, tracks, node2track):
    reg = [k for k, v in rec.R.items() if v is not None]
    cam_index = {img: i for i, img in enumerate(reg)}
    pt_ids = [tid for tid in rec.points]
    pt_index = {tid: i for i, tid in enumerate(pt_ids)}
    obs_cam, obs_pt, obs_uv = [], [], []
    for tid in pt_ids:
        for img, feat in tracks[tid].items():
            if img in cam_index:
                obs_cam.append(cam_index[img])
                obs_pt.append(pt_index[tid])
                obs_uv.append(features[img][0][feat])
    return reg, cam_index, pt_ids, np.array(obs_cam), np.array(obs_pt), np.array(obs_uv, np.float32)


def _bundle(rec, features, tracks, node2track, K, iters=150):
    reg, cam_index, pt_ids, oc, op, uv = _collect_observations(rec, features, tracks, node2track)
    if len(reg) < 2 or len(pt_ids) < 8 or len(oc) < 20:
        return
    quats = np.array([BA.rotmat_to_quat(rec.R[im]) for im in reg])
    trans = np.array([rec.t[im] for im in reg], np.float32)
    points = np.array([rec.points[tid] for tid in pt_ids], np.float32)
    q2, t2, X2, loss = BA.bundle_adjust(quats, trans, points, K, oc, op, uv,
                                        iters=iters, lr=3e-3)
    from ..rasterizer import quats_to_rotmats
    import mlx.core as mx
    Rmats = np.asarray(quats_to_rotmats(mx.array(q2)))
    for i, im in enumerate(reg):
        rec.R[im] = Rmats[i].astype(np.float32)
        rec.t[im] = t2[i].astype(np.float32)
    for i, tid in enumerate(pt_ids):
        rec.points[tid] = X2[i].astype(np.float32)


def _filter_points(rec, features, tracks, K, max_reproj_px):
    """Remove points that reproject badly or fall behind any observing camera."""
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    reg = {k for k, v in rec.R.items() if v is not None}
    drop = []
    for tid, X in rec.points.items():
        errs, bad = [], False
        for img, feat in tracks[tid].items():
            if img not in reg:
                continue
            Xc = rec.R[img] @ X + rec.t[img]
            if Xc[2] <= 1e-4:
                bad = True
                break
            u = fx * Xc[0] / Xc[2] + cx
            v = fy * Xc[1] / Xc[2] + cy
            errs.append(np.hypot(u - features[img][0][feat][0], v - features[img][0][feat][1]))
        if bad or (errs and np.median(errs) > max_reproj_px):
            drop.append(tid)
    for tid in drop:
        rec.points.pop(tid, None)


def _assign_colors(rec, features, tracks):
    for tid in rec.points:
        cols = []
        for img, feat in tracks[tid].items():
            f = features[img]
            if len(f) > 3 and f[3] is not None:      # optional per-feature color
                cols.append(f[3][feat])
        rec.colors[tid] = (np.mean(cols, axis=0) if cols
                           else np.array([0.5, 0.5, 0.5], np.float32))
