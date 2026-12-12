"""
Learn2Reg NLST (local subset: pairs 100-110 with images, lung masks and automatic keypoints) as pair caches
(mindset.data.cache) for training the lung models with keypoint supervision: fixed = baseline (_0000), moving = follow-up (_0001), already on one 1.5 mm grid
(no pre-alignment); the array axes match the COPD working frame (x to the patient's left, y posterior, z superior), so
world = 1.5 * voxel. Crop = fixed lung box + margin, trilinear resampling to s mm (default 1.2, as COPD).
Stored: f_kp / m_kp = Learn2Reg keypoints (training supervision); f_lm / m_lm = the local manual landmark files
(101-110). Caution: the moving landmark files of this copy are in a different frame than the moving images (a
rigid-like offset of 2-6 degrees / 5-25 voxels per case; after removing it they agree with the keypoints to ~1
voxel), so they are not used for evaluation.
usage: python nlst.py [--out DIR]     (DIR default: mindset.paths.EXTERNAL/nlst -> DIR/cache_1.2mm)
"""
import argparse, os
import sys
import numpy as np
import nibabel as nib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mindset import paths
from lung_common import resample

SRC = paths.NLST

ap = argparse.ArgumentParser()
ap.add_argument('--spacing', type=float, default=1.2)
ap.add_argument('--margin', type=float, default=10.)
ap.add_argument('--out', default=f'{paths.EXTERNAL}/nlst')
ap.add_argument('--cases', type=int, nargs='*', default=list(range(100, 111)))
a = ap.parse_args()
out = f'{a.out}/cache_{a.spacing:g}mm'
os.makedirs(out, exist_ok=True)
for c in a.cases:
    ld = lambda k, ph: nib.load(f'{SRC}/{k}Tr/NLST_{c:04d}_{ph:04d}.nii.gz')
    A = ld('images', 0).affine
    assert np.allclose(A, ld('images', 1).affine)
    img = [np.asarray(ld('images', p).dataobj, dtype=np.float32) for p in (0, 1)]
    msk = [np.asarray(ld('masks', p).dataobj) > 0 for p in (0, 1)]
    w = lambda v: v @ A[:3, :3].T + A[:3, 3]
    kp = [w(np.loadtxt(f'{SRC}/keypointsTr/NLST_{c:04d}_{p:04d}.csv', delimiter=',')) for p in (0, 1)]
    fn = f'{SRC}/landmarksTr/NLST_{c:04d}_0000.csv'
    lm = [w(np.loadtxt(fn.replace('_0000.', f'_{p:04d}.'), delimiter=',')) for p in (0, 1)] if os.path.exists(fn) \
        else [np.zeros((0, 3))] * 2
    idx = np.argwhere(msk[0])
    lo, hi = w(idx.min(0)) - a.margin, w(idx.max(0)) + a.margin
    shape = tuple(int(n) for n in np.ceil((hi - lo) / a.spacing) + 1)
    s = a.spacing
    I = [resample(x, A, lo, shape, s, cval=-1024).clip(-1024, 3071) for x in img]
    M = [resample(x.astype(np.float32), A, lo, shape, s) > .5 for x in msk]
    Am = np.eye(4); Am[:3, :3] = s * np.eye(3); Am[:3, 3] = lo
    np.savez_compressed(f'{out}/case{c}.npz', img_f=np.round(I[0]).astype(np.int16), img_m=np.round(I[1]).astype(np.int16),
                        seg_f=M[0].astype(np.uint8), seg_m=M[1].astype(np.uint8), s=s, S=np.ones(3), t=np.zeros(3), lo=lo,
                        lo_m=lo, Am=Am, shape=shape, f_lm=lm[0], m_lm=lm[1], f_kp=kp[0], m_kp=kp[1])
    t = lambda p: np.linalg.norm(p[0] - p[1], axis=1).mean() if len(p[0]) else np.nan
    print(f'NLST {c}: crop {shape} ({np.prod(shape) / 1e6:.1f} M)  landmarks {len(lm[0])} TRE0 {t(lm):5.2f} mm  '
          f'keypoints {len(kp[0])} disp {t(kp):5.2f} mm', flush=True)
