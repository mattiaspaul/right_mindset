"""Anatomical landmarks for AbdomenCTCT (inter-patient TRE) from TotalSegmentator v2 masks (<out>/ts/caseXX.nii.gz,
segmentation/totalsegmentator.sh abdomenctct): canonical points defined per structure, none of them a voxel-wise label overlap. All on the 2 mm RAS array
grid as voxel coordinates (x, y, z), z superior. A point is dropped when its structure touches the field of view where
the definition needs it (truncated vertebrae, kidney cut at the border, ...). Groups (bone, vessel, organ):
mindset.evaluation.metrics.landmark_group.

  vertebrae T9-L5, sacrum      centroids
  kidneys, spleen              superior / inferior poles (5 % extremes along the principal axis)
  femoral heads, iliac crests  top 20 mm of the femur, top slab of the hip bone
  liver dome / tip             top / bottom 4 mm slab
  aortic bifurcation, IVC confluence   bottom slab of aorta / IVC (only with both iliac arteries in the FOV)
  bladder                      centroid

usage: python abdomenctct_landmarks.py [--out DIR]     (reads DIR/ts/caseXX.nii.gz, writes DIR/caseXX.json)
"""
import argparse, glob, json, os, sys
import nibabel as nib
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mindset import paths

TS = dict(spleen=1, kidney_right=2, kidney_left=3, liver=5, urinary_bladder=21, sacrum=25, vertebrae_L5=27,
          vertebrae_L4=28, vertebrae_L3=29, vertebrae_L2=30, vertebrae_L1=31, vertebrae_T12=32, vertebrae_T11=33,
          vertebrae_T10=34, vertebrae_T9=35, aorta=52, inferior_vena_cava=63, iliac_artery_left=65,
          iliac_artery_right=66, femur_left=75, femur_right=76, hip_left=77, hip_right=78)
SLAB = 2                                                               # 2 slices = 4 mm


def largest_cc(m):
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    return lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)


def landmarks(seg):
    S = seg.shape
    out = {}

    def mask(name, min_vox=200):
        m = largest_cc(seg == TS[name])
        return m if m.sum() >= min_vox else None

    def inside(m, axes=(0, 1, 2)):                                    # does not touch the volume border
        idx = np.nonzero(m)
        return all(idx[a].min() > 0 and idx[a].max() < S[a] - 1 for a in axes)

    def centroid(m):
        return np.argwhere(m).mean(0)

    def zslab(m, top):
        p = np.argwhere(m)
        z = p[:, 2].max() if top else p[:, 2].min()
        return p[np.abs(p[:, 2] - z) < SLAB].mean(0)

    def poles(m):                                                     # 5% extremes along the principal axis
        p = np.argwhere(m).astype(float)
        c = p.mean(0)
        v = np.linalg.eigh(np.cov((p - c).T))[1][:, -1]
        v = v if v[2] >= 0 else -v                                     # first pole = superior
        t = (p - c) @ v
        return p[t >= np.quantile(t, .95)].mean(0), p[t <= np.quantile(t, .05)].mean(0)

    for n in [k for k in TS if k.startswith('vertebrae')] + ['sacrum']:
        m = mask(n, 1500)
        if m is not None and inside(m):
            out[n] = centroid(m)
    for side in ('left', 'right'):
        m = mask(f'kidney_{side}', 1000)
        if m is not None and inside(m):
            out[f'kidney_{side}_sup'], out[f'kidney_{side}_inf'] = poles(m)
        m = mask(f'femur_{side}', 500)
        if m is not None:
            p = np.argwhere(m)
            if p[:, 2].max() < S[2] - 1 and np.ptp(p[:, 2]) * 2 >= 30:
                out[f'femoral_head_{side}'] = p[p[:, 2] > p[:, 2].max() - 10].mean(0)   # top 20 mm
        m = mask(f'hip_{side}', 1000)
        if m is not None and np.argwhere(m)[:, 2].max() < S[2] - 1:
            out[f'iliac_crest_{side}'] = zslab(m, True)
    m = mask('spleen', 1000)
    if m is not None and inside(m):
        out['spleen_sup'], out['spleen_inf'] = poles(m)
    m = mask('liver', 5000)
    if m is not None:
        z = np.argwhere(m)[:, 2]
        if z.max() < S[2] - 1:
            out['liver_dome'] = zslab(m, True)
        if z.min() > 0:
            out['liver_tip'] = zslab(m, False)
    il = all((seg == TS[f'iliac_artery_{s}']).sum() >= 50 for s in ('left', 'right'))   # bifurcation inside the FOV
    for n, k in (('aorta', 'aortic_bifurcation'), ('inferior_vena_cava', 'ivc_confluence')):
        m = mask(n, 500)
        if m is not None and il and np.argwhere(m)[:, 2].min() > 0:
            out[k] = zslab(m, False)
    m = mask('urinary_bladder', 300)
    if m is not None and inside(m):
        out['bladder'] = centroid(m)
    return {k: [float(x) for x in v] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=paths.ABD_LANDMARKS)
    ap.add_argument('--ts', default=None, help='folder of the TotalSegmentator outputs (default OUT/ts)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in sorted(glob.glob(f'{a.ts or a.out + "/ts"}/case*.nii.gz')):
        c = int(os.path.basename(f)[4:6])
        L = landmarks(np.asarray(nib.load(f).dataobj).astype(np.uint8))
        json.dump(L, open(f'{a.out}/case{c:02d}.json', 'w'), indent=1)
        print(f'case {c:2d}: {len(L):2d} landmarks  ' + ' '.join(sorted(L)), flush=True)


if __name__ == '__main__':
    main()
