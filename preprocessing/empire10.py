"""EMPIRE10 inspiration / expiration breath-hold pairs as training data for the lung models (EMPIRE10 has no public
landmarks; supervision = corrField correspondences).

Pairs 01 07 08 14 18 20 21 28: lung volume ratio exhale / inhale 0.42-0.80, 0.7 mm slices. (13 16 17 23 barely change
volume (ratio 1.05-1.22) and have 1.25-2.5 mm slices: another category, excluded.) EMPIRE's '_Fixed' scan is the
expiration: fixed = inspiration ('_Moving'), moving = expiration ('_Fixed'), as for COPD.

The orientation codes of the MetaImage headers are unreliable (21 is labelled RAI but oriented like the RPI cases,
13 vice versa): y is flipped when the bone centroid lies anterior of the body centroid, so that the working frame is
x -> patient left, y -> posterior, z -> superior. Lung masks: the provided EMPIRE10 masks.

cache      lung-box scaling + MIND affine pre-alignment, 1.2 mm crop (lung_common.prealign)
keypoints  corrField (Lung250M-4B implementation at mindset.paths.CORRFIELD, default parameters, keypoints inside the
           fixed lungs) -> f_kp / m_kp (world mm) added to the caches

usage: python empire10.py cache [--out DIR]          (DIR default: mindset.paths.EXTERNAL/empire -> DIR/cache_1.2mm)
       python empire10.py keypoints [--out DIR]
"""
import argparse, contextlib, io, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mindset import paths
from lung_common import prealign

CASES = [1, 7, 8, 14, 18, 20, 21, 28]


def read_mhd(fn):
    h = dict(l.split(' = ', 1) for l in open(fn).read().strip().splitlines())
    dim = [int(x) for x in h['DimSize'].split()]
    sp = np.array([float(x) for x in h['ElementSpacing'].split()])
    dt = {'MET_SHORT': '<i2', 'MET_UCHAR': 'u1', 'MET_USHORT': '<u2', 'MET_FLOAT': '<f4'}[h['ElementType']]
    return np.fromfile(fn.replace('.mhd', '.raw'), dtype=dt).reshape(dim[::-1]).transpose(2, 1, 0), sp


def load(c, which):
    img, sp = read_mhd(f'{paths.EMPIRE10}/scans/{c:02d}_{which}.mhd')
    lung = read_mhd(f'{paths.EMPIRE10}/lungMasks/{c:02d}_{which}.mhd')[0] > 0
    img = img.astype(np.float32)
    zs = np.argwhere(lung.any((0, 1)))[:, 0]
    sl = img[:, :, (zs.min() + zs.max()) // 2 - 10:(zs.min() + zs.max()) // 2 + 10]
    yb = np.argwhere(sl > 200)[:, 1].mean() - np.argwhere(sl > -400)[:, 1].mean()   # bone vs body centroid (y)
    A = np.diag(list(sp) + [1.])
    if yb < 0:                                                        # spine at small y -> flip y
        A[1, 1], A[1, 3] = -sp[1], (img.shape[1] - 1) * sp[1]
    return dict(img=img, A=A, lung=lung, lm=np.zeros((0, 3)))


def cache(d, cases, spacing):
    os.makedirs(d, exist_ok=True)
    for c in cases:
        P = prealign(load(c, 'Moving'), load(c, 'Fixed'), spacing)    # fixed = inspiration, moving = expiration
        np.savez_compressed(f'{d}/case{c}.npz', **P)
        dice = 2 * (P['seg_f'] & P['seg_m']).sum() / (P['seg_f'].sum() + P['seg_m'].sum())
        print(f"EMPIRE {c:02d}: crop {P['shape']}  S {np.round(P['S'], 3)}  lung Dice after affine {dice:.3f}", flush=True)


def keypoints(d, cases, dev='cuda'):
    sys.path.insert(0, paths.CORRFIELD)
    from corrfield import corrfield
    for c in cases:
        fn = f'{d}/case{c}.npz'
        z = dict(np.load(fn))
        T = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None].to(dev)
        with contextlib.redirect_stdout(io.StringIO()):
            _, kf, km = corrfield(T(z['img_f']), T(z['seg_f'] > 0), T(z['img_m']), 2.5, 150., 5., 1, 0., 1.4, 1.,
                                  [16, 8], [6, 3], [2, 1], [3, 2], ['n', 'n'])
        kf, km = kf[0].cpu().numpy().astype(np.float64), km[0].cpu().numpy().astype(np.float64)   # crop voxels
        z.update(f_kp=z['lo'] + float(z['s']) * kf, m_kp=km @ z['Am'][:3, :3].T + z['Am'][:3, 3])
        np.savez_compressed(fn, **z)
        print(f'EMPIRE {c:02d}: {len(kf)} corrField correspondences', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['cache', 'keypoints'])
    ap.add_argument('--out', default=f'{paths.EXTERNAL}/empire')
    ap.add_argument('--cases', type=int, nargs='*', default=CASES)
    ap.add_argument('--spacing', type=float, default=1.2)
    a = ap.parse_args()
    d = f'{a.out}/cache_{a.spacing:g}mm'
    cache(d, a.cases, a.spacing) if a.step == 'cache' else keypoints(d, a.cases)
