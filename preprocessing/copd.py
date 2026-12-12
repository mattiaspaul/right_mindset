"""DIR-Lab COPDgene (10 inspiration / expiration breath-hold CT pairs, 300 landmarks each): test set of the lung
experiments.

convert  raw .img (int16 little endian, 512 x 512 x Z, x fastest; stored HU + 1024, -2000 outside the reconstruction
         FOV) -> HU NIfTI with RAS affines (array x runs to the patient's left, y posterior, z inferior: all axes
         negated; in-plane spacing from the DIR-Lab table, 2.5 mm slices) and landmarks (1-based voxels) in world mm.
         The initial TRE reproduces the DIR-Lab values (mean 23.36 mm).
(lungs)  TotalSegmentator lung lobes: segmentation/totalsegmentator.sh copd <out>
cache    fixed = inspiration, moving = expiration; lung masks = union of the 5 lobes; working frame = RAS with x, y
         negated (orientation of the AbdomenCTCT training data); lung-box scaling + MIND affine pre-alignment and
         1.2 mm crop (lung_common.prealign) -> <out>/cache_affineb_1.2mm/caseN.npz

usage: python copd.py convert [--out DIR]          (DIR default: mindset.paths.EXTERNAL/copd)
       bash segmentation/totalsegmentator.sh copd DIR
       python copd.py cache [--out DIR] [--cases 1 4]
"""
import argparse, os, sys
import numpy as np
import nibabel as nib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mindset import paths
from lung_common import prealign

SPACING = {1: .625, 2: .645, 3: .652, 4: .590, 5: .647, 6: .633, 7: .625, 8: .586, 9: .664, 10: .742}
TRE0 = {1: 26.33, 2: 21.79, 3: 12.64, 4: 29.58, 5: 30.08, 6: 28.46, 7: 21.60, 8: 26.46, 9: 14.86, 10: 21.81}  # DIR-Lab
LOBES = [10, 11, 12, 13, 14]                                          # TotalSegmentator v2 lung lobe labels
FLIP_XY = np.diag([-1., -1., 1., 1.])                                 # RAS -> working frame


def ras_affine(c):
    return np.diag([-SPACING[c], -SPACING[c], -2.5, 1.])


def convert(out):
    os.makedirs(f'{out}/nifti', exist_ok=True)
    lm = {}
    for c in range(1, 11):
        for ph in ('i', 'e'):
            raw = np.fromfile(f'{paths.COPD}/copd{c}_{ph}BHCT.img', dtype='<i2').reshape(-1, 512, 512).transpose(2, 1, 0)
            img = np.where(raw == -2000, 0, raw).astype(np.int16) - 1024
            nib.save(nib.Nifti1Image(img, ras_affine(c)), f'{out}/nifti/copd{c}_{ph}BH.nii.gz')
            v = np.loadtxt(f'{paths.COPD}/copd{c}_300_{ph}BH_xyz_r1.txt') - 1
            lm[ph] = v @ ras_affine(c)[:3, :3].T + ras_affine(c)[:3, 3]
            np.savetxt(f'{out}/nifti/copd{c}_{ph}BH_lm_mm.txt', lm[ph], fmt='%.3f')
        print(f"copd{c}: initial TRE {np.linalg.norm(lm['i'] - lm['e'], axis=1).mean():.2f} mm (DIR-Lab {TRE0[c]:.2f})", flush=True)


def load(out, c, ph):
    im = nib.load(f'{out}/nifti/copd{c}_{ph}BH.nii.gz')
    lab = np.asarray(nib.load(f'{out}/ts/copd{c}_{ph}BH.nii.gz').dataobj)
    lm = np.loadtxt(f'{out}/nifti/copd{c}_{ph}BH_lm_mm.txt') * np.array([-1., -1., 1.])
    return dict(img=np.asarray(im.dataobj, dtype=np.float32), A=FLIP_XY @ im.affine, lung=np.isin(lab, LOBES), lm=lm)


def cache(out, cases, spacing):
    d = f'{out}/cache_affineb_{spacing:g}mm'
    os.makedirs(d, exist_ok=True)
    for c in cases:
        P = prealign(load(out, c, 'i'), load(out, c, 'e'), spacing, round_before_fit=True)
        np.savez_compressed(f'{d}/case{c}.npz', **P)
        p = (P['f_lm'] - P['lo']) / P['s']
        pre = np.linalg.norm(p @ P['Am'][:3, :3].T + P['Am'][:3, 3] - P['m_lm'], axis=1).mean()
        dice = 2 * (P['seg_f'] & P['seg_m']).sum() / (P['seg_f'].sum() + P['seg_m'].sum())
        print(f"copd{c}: crop {P['shape']}  S {np.round(P['S'], 3)}  pre-aligned TRE {pre:5.2f} mm  lung Dice {dice:.3f}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['convert', 'cache'])
    ap.add_argument('--out', default=f'{paths.EXTERNAL}/copd')
    ap.add_argument('--cases', type=int, nargs='*', default=list(range(1, 11)))
    ap.add_argument('--spacing', type=float, default=1.2)
    a = ap.parse_args()
    convert(a.out) if a.step == 'convert' else cache(a.out, a.cases, a.spacing)
