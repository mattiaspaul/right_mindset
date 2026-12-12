"""2 mm pair caches of the out-of-domain abdominal data sets (format: mindset.data.cache), for evaluating the
AbdomenCTCT-trained models (AbdomenCTCT is 2 mm):

  liverDIR                   40 intra-patient CT pairs, liver landmarks (1-based voxel indices)
  Abdominal-DIR-QA           30 intra-patient CT pairs, vessel-bifurcation landmarks (0-based; flagged ones separate)

Per pair: HU images; TotalSegmentator organ masks (segmentation/organ_masks.py ts); translation pre-alignment
maximising the summed overlap of the organ masks visible in both scans (FFT cross-correlation at 4 mm, in-plane
|t| <= 60 mm, along z <= 400 mm); crop = fixed body box (HU > -400, largest component) + 10 mm, enlarged to contain
all fixed landmarks; trilinear resampling to 2 mm, HU window [-1024, 3071]; organ labels nearest neighbour.
Then: field-of-view masks fov_f / fov_m (crop voxels inside the original scans; registration crops to their overlap),
and a copy of every cache with the AbdomenCTCT nnU-Net labels (organ_masks.py nnunet) as seg_f / seg_m.

liverDIR world axes are RAS, which on the ascending crop grid gives an in-plane 180-degree rotation relative to
AbdomenCTCT (and DIR-QA): world x / y are negated so the trained models see their training orientation (a rotation,
not a mirror).

usage: python external_abdomen.py --dataset liverdir [--cases 1 2] [--out DIR]   (DIR default: mindset.paths.EXTERNAL)
       python external_abdomen.py --dataset dirqa
"""
import argparse, os, sys
import nibabel as nib
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mindset import paths

FLIP_XY = np.diag([-1., -1., 1., 1.])


# ------------------------------------------------------------------------------------------------ geometry helpers
def to_world(A, ijk):
    return ijk @ A[:3, :3].T + A[:3, 3]


def resample(vol, A, origin, shape, s, order=1, cval=0.):
    """sample vol (affine A) on the world grid origin + s * (i, j, k), i, j, k < shape"""
    grid = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing='ij'), -1) * s + origin
    Ai = np.linalg.inv(A)
    ijk = (grid.reshape(-1, 3) @ Ai[:3, :3].T + Ai[:3, 3]).T
    return ndimage.map_coordinates(vol, ijk, order=order, mode='constant', cval=cval).reshape(shape).astype(np.float32)


def body_mask(img):
    """HU > -400, opened, largest component, holes filled slice-wise"""
    body = ndimage.binary_opening(img > -400, iterations=2)
    lab, n = ndimage.label(body)
    if n > 1:
        body = lab == (np.argmax(ndimage.sum(body, lab, range(1, n + 1))) + 1)
    return np.stack([ndimage.binary_fill_holes(body[..., k]) for k in range(body.shape[2])], -1)


# ------------------------------------------------------------------------------------------------ loading
def load_liverdir(c):
    out = {}
    M = paths.ORGAN_MASKS['liverdir']
    for k in (1, 2):
        im = nib.load(f'{paths.LIVERDIR}/case{c}_img{k}.nii')
        A = FLIP_XY @ im.affine
        lm = to_world(im.affine, np.loadtxt(f'{paths.LIVERDIR}/case{c}_landmarks{k}.txt', delimiter=',') - 1)
        out[k] = dict(img=np.asarray(im.dataobj, dtype=np.float32) - 1024, A=A, lm=lm * np.array([-1., -1., 1.]),
                      organs=np.asarray(nib.load(f'{M}/case{c}_img{k}_organs.nii.gz').dataobj).astype(np.uint8))
    return out


def load_dirqa(c):
    out = {}
    M = paths.ORGAN_MASKS['dirqa']
    lm = lambda f: np.loadtxt(f, delimiter=',', ndmin=2) if os.path.exists(f) and os.path.getsize(f) else np.zeros((0, 3))
    for k in (1, 2):
        im = nib.load(f'{paths.DIRQA}/case{c}_img{k}.nii.gz')
        out[k] = dict(img=np.maximum(np.asarray(im.dataobj, dtype=np.float32) - 1024., -1024.), A=im.affine,   # HU+1024
                      lm=to_world(im.affine, lm(f'{paths.DIRQA}/case{c}_landmarks{k}.txt')),
                      lm_flag=to_world(im.affine, lm(f'{paths.DIRQA}/case{c}_flagged_landmarks{k}.txt')),
                      organs=np.asarray(nib.load(f'{M}/case{c}_img{k}_organs.nii.gz').dataobj).astype(np.uint8))
    return out


SOURCE = {'liverdir': (load_liverdir, lambda c, k: f'{paths.LIVERDIR}/case{c}_img{k}.nii', range(1, 41)),
          'dirqa': (load_dirqa, lambda c, k: f'{paths.DIRQA}/case{c}_img{k}.nii.gz', range(1, 31))}


# ------------------------------------------------------------------------------------------------ pre-processing
def body_box(img, A, s=4.):
    """world bounding box of the body, computed at s mm"""
    lo = to_world(A, np.zeros((1, 3)))[0]
    hi = to_world(A, np.array(img.shape, dtype=np.float32)[None] - 1)[0]
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    shape = tuple(int(n) for n in np.ceil((hi - lo) / s) + 1)
    idx = np.argwhere(body_mask(resample(img, A, lo, shape, s, cval=-1024)))
    return lo + idx.min(0) * s, lo + idx.max(0) * s


def label_translation(f, m, s=4., max_xy=60., max_z=400.):
    """world translation t (moving = fixed + t) maximising the summed overlap of the organ masks present in both scans
    (each normalised by its size), FFT cross-correlation at s mm on a common grid; only plausible shifts"""
    import torch
    def box(d):
        lo = to_world(d['A'], np.zeros((1, 3)))[0]
        hi = to_world(d['A'], np.array(d['organs'].shape, dtype=np.float32)[None] - 1)[0]
        return np.minimum(lo, hi), np.maximum(lo, hi)
    (lf, hf), (lm, hm) = box(f), box(m)
    lo, hi = np.minimum(lf, lm), np.maximum(hf, hm)
    shape = tuple(int(n) for n in np.ceil((hi - lo) / s) + 1)
    seg = lambda d: torch.from_numpy(np.round(resample(d['organs'].astype(np.float32), d['A'], lo, shape, s,
                                                        order=0)).astype(np.int64))
    X, Y = seg(f), seg(m)
    P = [2 * n for n in shape]
    cc = 0
    for l in sorted(set(np.unique(X.numpy())) & set(np.unique(Y.numpy())) - {0}):
        x, y = (X == l).float(), (Y == l).float()
        cc = cc + torch.fft.irfftn(torch.fft.rfftn(y, P).conj() * torch.fft.rfftn(x, P), P) / (x.sum() * y.sum()).sqrt()
    ks = [torch.fft.fftfreq(n, 1. / n) for n in P]                     # signed shift index per axis
    ok = ((ks[0].abs() * s <= max_xy)[:, None, None] & (ks[1].abs() * s <= max_xy)[None, :, None]
          & (ks[2].abs() * s <= max_z)[None, None, :])
    cc = torch.where(ok, cc, torch.full_like(cc, -1e9))
    k = np.array(np.unravel_index(int(cc.argmax()), P))
    k = np.where(k > np.array(P) // 2, k - np.array(P), k)
    return -k * s


def fov_mask(path, flip, origin, shape, s):
    """crop voxels (grid origin + s * i) that lie inside the original scan"""
    h = nib.load(path)
    A = FLIP_XY @ h.affine if flip else h.affine
    Ai = np.linalg.inv(A)
    grid = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing='ij'), -1) * s + origin
    ijk = grid.reshape(-1, 3) @ Ai[:3, :3].T + Ai[:3, 3]
    return ((ijk >= -0.5) & (ijk <= np.array(h.shape[:3]) - 0.5)).all(1).reshape(shape).astype(np.uint8)


def prepare(ds, c, s=2., margin=10., window=(-1024, 3071)):
    load, path, _ = SOURCE[ds]
    d = load(c)
    f, m = d[1], d[2]
    t = label_translation(f, m)
    lo, hi = body_box(f['img'], f['A'])
    if len(f['lm']):
        lo, hi = np.minimum(lo, f['lm'].min(0)), np.maximum(hi, f['lm'].max(0))
    lo, hi = lo - margin, hi + margin
    shape = tuple(int(n) for n in np.ceil((hi - lo) / s) + 1)
    seg = lambda x, o: np.round(resample(x['organs'].astype(np.float32), x['A'], o, shape, s, order=0)).astype(np.uint8)
    P = dict(img_f=np.round(resample(f['img'], f['A'], lo, shape, s, cval=-1024).clip(*window)).astype(np.int16),
             img_m=np.round(resample(m['img'], m['A'], lo + t, shape, s, cval=-1024).clip(*window)).astype(np.int16),
             seg_f=seg(f, lo), seg_m=seg(m, lo + t), s=s, t=t, lo=lo, shape=shape, f_lm=f['lm'], m_lm=m['lm'],
             f_org=np.zeros(1, np.uint8), m_org=np.zeros(1, np.uint8),
             f_lmflag=f.get('lm_flag', np.zeros((0, 3))), m_lmflag=m.get('lm_flag', np.zeros((0, 3))),
             fov_f=fov_mask(path(c, 1), ds == 'liverdir', lo, shape, s),
             fov_m=fov_mask(path(c, 2), ds == 'liverdir', lo + t, shape, s))
    return P


def nnunet_labels(ds, c, P):
    """seg_f / seg_m from the AbdomenCTCT nnU-Net predictions, on the same crop"""
    out = dict(P)
    for k, origin, img in (('f', P['lo'], 1), ('m', P['lo'] + P['t'], 2)):
        pr = nib.load(f'{paths.NNUNET_PRED}/pred_{ds}/case{c}_img{img}.nii.gz')
        A = FLIP_XY @ pr.affine if ds == 'liverdir' else pr.affine
        out[f'seg_{k}'] = np.round(resample(np.asarray(pr.dataobj).astype(np.float32), A, origin, P['shape'], P['s'],
                                            order=0)).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(SOURCE))
    ap.add_argument('--cases', type=int, nargs='*', default=None)
    ap.add_argument('--spacing', type=float, default=2.)
    ap.add_argument('--out', default=paths.EXTERNAL)
    a = ap.parse_args()
    ts_dir, nn_dir = f'{a.out}/{a.dataset}_{a.spacing:g}mm', f'{a.out}/{a.dataset}_nnunet_{a.spacing:g}mm'
    for d in (ts_dir, nn_dir):
        os.makedirs(d, exist_ok=True)
    for c in a.cases or SOURCE[a.dataset][2]:
        P = prepare(a.dataset, c, a.spacing)
        np.savez_compressed(f'{ts_dir}/case{c}.npz', **P)
        np.savez_compressed(f'{nn_dir}/case{c}.npz', **nnunet_labels(a.dataset, c, P))
        p = (P['f_lm'] - P['lo']) / P['s']
        inside = ((p >= 0) & (p <= np.array(P['shape']) - 1)).all(1).mean() * 100
        pre = np.linalg.norm(P['f_lm'] + P['t'] - P['m_lm'], axis=1).mean()
        print(f"case{c:2d}: crop {P['shape']}  t {np.round(P['t'], 1)}  landmarks {len(P['f_lm'])} ({inside:.0f}% inside)  "
              f"pre-aligned TRE {pre:5.1f} mm  FOV f {P['fov_f'].mean():.3f} m {P['fov_m'].mean():.3f}", flush=True)


if __name__ == '__main__':
    main()
