"""Training losses. All act on the feature grid (fields in feature voxels) unless stated otherwise.

* soft_dice: label overlap of fixed vs warped moving soft one-hot labels (AbdomenCTCT supervision).
* nonlocal_loss: target (one-hot labels, or MIND for the unsupervised variant) at the PDD control points vs its
  expectation under the PDD label distribution: supervises the discrete stage directly (pdd2.5-style).
* mind_ssd: MIND SSD after the final warp (unsupervised variant).
* fold_penalty: mean negative Jacobian determinant part.
* point_loss: mean TRE (mm) of corresponding points, for landmark / keypoint supervision on the lung data.
"""
import numpy as np
import torch
import torch.nn.functional as F
from .toolbox.grid import sample, warp, jacobian_det, sample_points
from .registration.pdd import _ck


def soft_labels(seg, labels, dev, pool=2):
    """integer label volume (numpy) -> soft one-hot (1, L, ...) on the feature grid"""
    s = torch.from_numpy(seg.astype(np.int64)).to(dev)
    return F.avg_pool3d(torch.stack([(s == l).float() for l in labels])[None], pool)


def label_weights(soft_label_list):
    """inverse square-root label frequency over training cases, mean 1, clipped at 5"""
    freq = torch.stack([s.mean((0, 2, 3, 4)) for s in soft_label_list]).mean(0)
    w = 1 / freq.clamp_min(1e-6).sqrt()
    return (w / w.mean()).clamp(max=5.)


def soft_dice(Sf, Sw, min_vox=10.):
    """mean soft Dice over the labels present in both (1, L, X, Y, Z) volumes"""
    valid = (Sf.sum((0, 2, 3, 4)) > min_vox) & (Sw.sum((0, 2, 3, 4)) > min_vox)
    inter = (Sf * Sw).sum((0, 2, 3, 4))
    d = 2 * inter / (Sf.sum((0, 2, 3, 4)) + Sw.sum((0, 2, 3, 4)) + 1e-6)
    return d[valid].mean() if valid.any() else d.sum() * 0


def _nl_chunk(Tm, P, off, p):
    mov = sample(Tm, (P[:, :, None] + off[:, None, :])[None])[0]       # (C, P, Lc)
    return torch.einsum('cpl,pl->cp', mov, p)


def nonlocal_loss(soft, pts, Tf, Tm, offsets, chunk=256):
    """fixed target Tf at the control points vs the expected moving target sum_l p_l Tm(p + off_l) under the PDD
    label distribution soft (P, L); Tf, Tm fixed volumes on the feature grid"""
    P = pts[0].reshape(3, -1)
    fix = sample(Tf, P[None, :, :, None])[0, :, :, 0]                    # (C, P)
    exp = 0
    for s in range(0, offsets.shape[0], chunk):
        off = offsets[s:s + chunk].t().to(P.dtype)
        exp = exp + _ck(_nl_chunk, Tm, P, off, soft[:, s:s + chunk])
    return ((exp - fix) ** 2).mean()


def mind_ssd(Tf, Tm, u):
    return ((warp(Tm, u) - Tf) ** 2).mean()


def fold_penalty(u):
    return torch.relu(-jacobian_det(u)).mean()


def point_loss(u, pf, pm, Af, Am):
    """mean TRE (mm): fixed points pf (N, 3, world mm) -> fixed crop voxels (inverse of Af, 4x4 crop voxel -> world)
    -> + u (feature-grid field, feature voxels, sampled trilinearly) -> moving world via Am, vs pm (N, 3)"""
    Ai = torch.linalg.inv(Af)
    p = pf @ Ai[:3, :3].t() + Ai[:3, 3]                                 # full-res crop voxels
    q = p + sample_points(u, (p - 0.5) / 2) * 2
    return (q @ Am[:3, :3].t() + Am[:3, 3] - pm).norm(dim=1).mean()
