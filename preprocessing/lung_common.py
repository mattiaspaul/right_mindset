"""Shared pre-alignment of inspiration / expiration lung CT pairs (COPD, EMPIRE10) onto one isotropic crop grid:

1. lung-box scaling: per-axis scale S (clipped to [0.75, 1.33]) and translation mapping the fixed lung bounding box
   onto the moving one; crop = fixed lung box + margin;
2. MIND affine: 12 parameters, q = c + (I + L)(i - c) + t in crop voxels, Adam on the MIND-SSC SSD (dilation 2,
   radius 1) of the lung-filled images (mindset.features.lung_fill), plus the smoothed lung masks as two extra
   channels (weight 1); coarse to fine (4x, 2x the crop spacing, 150 iterations each), data term inside the 5 mm
   dilated fixed lungs; initialised by an exhaustive translation search (+-3 steps of 8 crop voxels) over the whole box;
3. the moving scan is resampled once from the original volume with the composed map Am (crop voxel -> moving world).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from mindset.features.ssc import ssc
from mindset.features import lung_fill


def to_world(A, ijk):
    return ijk @ A[:3, :3].T + A[:3, 3]


def lung_box(lung, A):
    """world bounding box of a lung mask"""
    idx = np.argwhere(lung)
    w = to_world(A, np.stack((idx.min(0), idx.max(0))).astype(np.float64))
    return w.min(0), w.max(0)


def resample(vol, A, origin, shape, step, order=1, cval=0.):
    """sample vol (affine A) on the world grid origin + step * (i, j, k) (step scalar or per axis)"""
    g = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing='ij'), -1) * step + origin
    Ai = np.linalg.inv(A)
    ijk = (g.reshape(-1, 3) @ Ai[:3, :3].T + Ai[:3, 3]).T
    return ndimage.map_coordinates(vol, ijk, order=order, mode='constant', cval=cval).reshape(shape).astype(np.float32)


def resample_m(vol, A, M, shape, order=1, cval=0.):
    """sample vol (affine A) at world M (i, j, k, 1) for crop voxels i, j, k < shape"""
    g = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing='ij'), -1).reshape(-1, 3)
    T = np.linalg.inv(A) @ M
    ijk = (g @ T[:3, :3].T + T[:3, 3]).T
    return ndimage.map_coordinates(vol, ijk, order=order, mode='constant', cval=cval).reshape(shape).astype(np.float32)


def translation_search(Ff, Fm, r):
    """exhaustive integer shift (|shift| <= r feature voxels) minimising the feature SSD -> shift"""
    Mp = F.pad(Fm, [r] * 6, mode='replicate')
    X, Y, Z = Ff.shape[2:]
    best, arg = None, (0, 0, 0)
    for i in range(2 * r + 1):
        for j in range(2 * r + 1):
            for k in range(2 * r + 1):
                d = ((Mp[:, :, i:i + X, j:j + Y, k:k + Z] - Ff) ** 2).sum()
                if best is None or d < best:
                    best, arg = d, (i - r, j - r, k - r)
    return arg


def fit_affine(img_f, img_m, mask_f, seg_f, seg_m, dev, iters=(150, 150), lr=(2e-3, 0.5), search=3, mask_w=1.):
    """-> 3x4 affine (crop voxels): fixed crop voxel -> moving crop voxel of the scaled pre-alignment"""
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None].to(dev)
    If, Im, Mf, Sf, Sm = T(img_f) / 1000., T(img_m) / 1000., T(mask_f), T(seg_f), T(seg_m)
    L = torch.zeros(3, 3, device=dev, requires_grad=True)
    t = torch.zeros(3, device=dev, requires_grad=True)
    c = (torch.tensor(img_f.shape, device=dev, dtype=torch.float32) - 1) / 2

    def feats(f):
        sm = lambda x: F.avg_pool3d(F.avg_pool3d(x, f), 5, 1, 2)
        return (torch.cat((ssc(F.avg_pool3d(If, f), 2, 1), mask_w * sm(Sf)), 1),
                torch.cat((ssc(F.avg_pool3d(Im, f), 2, 1), mask_w * sm(Sm)), 1))
    if search:
        with torch.no_grad():
            sh = translation_search(*feats(8), search)
        t.data = torch.tensor(sh, device=dev, dtype=torch.float32) * 8
    for n, f in zip(iters, (4, 2)):
        Ff, Fm = feats(f)
        w = F.avg_pool3d(Mf, f)
        sh = Ff.shape[2:]
        g = torch.stack(torch.meshgrid(*[torch.arange(m, device=dev, dtype=torch.float32) * f + (f - 1) / 2 for m in sh],
                                       indexing='ij'), -1).view(-1, 3)
        opt = torch.optim.Adam([dict(params=[L], lr=lr[0]), dict(params=[t], lr=lr[1])])
        for _ in range(n):
            q = c + (g - c) @ (torch.eye(3, device=dev) + L).t() + t     # moving crop voxels
            qn = ((q - (f - 1) / 2) / f) / (torch.tensor(sh, device=dev) - 1) * 2 - 1
            Fw = F.grid_sample(Fm, qn.flip(-1).view(1, 1, 1, -1, 3), align_corners=True).view(Fm.shape[1], *sh)
            loss = ((Fw - Ff[0]) ** 2).sum(0).mul(w[0, 0]).sum() / w.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    A = (torch.eye(3, device=dev) + L).detach().cpu().numpy()
    return np.concatenate((A, (c.cpu().numpy() - A @ c.cpu().numpy() + t.detach().cpu().numpy())[:, None]), 1)


def prealign(f, m, spacing=1.2, margin=10., dev='cuda', round_before_fit=False):
    """f, m: dict(img = HU, A = affine to the working frame, lung = bool mask, lm = world points (N, 3))
    -> cache dict (mindset.data.cache format). round_before_fit: fit the affine on int16-rounded images (as the
    published COPD caches, which were built in two passes)"""
    (lf, hf), (lm_, hm) = lung_box(f['lung'], f['A']), lung_box(m['lung'], m['A'])
    S = np.clip((hm - lm_) / (hf - lf), .75, 1.33)
    cf, cm = (lf + hf) / 2, (lm_ + hm) / 2
    lo, hi = lf - margin, hf + margin
    shape = tuple(int(n) for n in np.ceil((hi - lo) / spacing) + 1)
    s = spacing
    lo_m = cm + S * (lo - cf)
    img_f = resample(f['img'], f['A'], lo, shape, s, cval=-1024).clip(-1024, 3071)
    img_m = resample(m['img'], m['A'], lo_m, shape, s * S, cval=-1024).clip(-1024, 3071)
    seg_f = resample(f['lung'].astype(np.float32), f['A'], lo, shape, s) > .5
    seg_m = resample(m['lung'].astype(np.float32), m['A'], lo_m, shape, s * S) > .5
    if round_before_fit:
        img_f, img_m = np.round(img_f).astype(np.int16).astype(np.float32), np.round(img_m).astype(np.int16).astype(np.float32)
    mask = ndimage.binary_dilation(seg_f, iterations=round(5 / s)).astype(np.float32)
    Q = fit_affine(lung_fill(img_f, seg_f), lung_fill(img_m, seg_m), mask, seg_f, seg_m, dev)
    M0 = np.eye(4)
    M0[:3, :3], M0[:3, 3] = np.diag(s * S), lo_m
    Am = M0 @ np.vstack((Q, [0, 0, 0, 1]))
    img_m = resample_m(m['img'], m['A'], Am, shape, cval=-1024).clip(-1024, 3071)
    seg_m = resample_m(m['lung'].astype(np.float32), m['A'], Am, shape) > .5
    return dict(img_f=np.round(img_f).astype(np.int16), img_m=np.round(img_m).astype(np.int16),
                seg_f=seg_f.astype(np.uint8), seg_m=seg_m.astype(np.uint8), s=s, S=S, t=lo_m - lo, lo=lo, lo_m=lo_m,
                Am=Am, shape=shape, f_lm=f['lm'], m_lm=m['lm'])
