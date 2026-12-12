"""Pre-processed pairs of the external / lung data sets (written by preprocessing/*.py), one .npz per pair:

  img_f, img_m   int16 HU on one common isotropic crop grid (X, Y, Z), spacing s mm, moving pre-aligned
  seg_f, seg_m   uint8 organ labels (abdomen: TotalSegmentator or nnU-Net) or lung masks (thorax)
  lo             world position (mm) of fixed crop voxel 0: fixed world = lo + s * i
  Am             4x4 map crop voxel -> moving world (pre-alignment); older abdominal caches store a translation t
                 instead (moving world = lo + t + s * i)
  f_lm, m_lm     corresponding landmarks, world mm (evaluation)
  f_kp, m_kp     optional automatic correspondences, world mm (training supervision)
  fov_f, fov_m   optional field-of-view masks (crop voxels inside the original scans)

Registration on the crop grid gives u (fixed crop voxel x <-> moving crop voxel x + u(x)), so every TRE is
|Am (p + u(p)) - m_lm| with p the fixed landmark in crop voxels.
"""
import numpy as np


def load(fn, points='lm'):
    """-> dict with float32 images, masks, s, shape, Af / Am (4x4), pf / pm (points: 'lm' or 'kp', world mm)"""
    d = np.load(fn)
    s = float(d['s'])
    P = dict(img_f=d['img_f'].astype(np.float32), img_m=d['img_m'].astype(np.float32), seg_f=d['seg_f'],
             seg_m=d['seg_m'], s=s, shape=tuple(int(x) for x in d['shape']))
    P['Af'] = np.eye(4)
    P['Af'][:3, :3], P['Af'][:3, 3] = s * np.eye(3), d['lo']
    if 'Am' in d:
        P['Am'] = d['Am']
    else:
        P['Am'] = P['Af'].copy()
        if 'lo_m' in d:                                                 # scaled pre-alignment
            P['Am'][:3, :3], P['Am'][:3, 3] = np.diag(s * d['S']), d['lo_m']
        else:                                                           # translation
            P['Am'][:3, 3] = d['lo'] + d['t']
    P['pf'], P['pm'] = (d['f_kp'], d['m_kp']) if points == 'kp' else (d['f_lm'], d['m_lm'])
    for k in ('fov_f', 'fov_m'):
        if k in d:
            P[k] = d[k]
    return P


def crop_overlap(P, margin=5):
    """restrict a pair to the bounding box of the overlap of both fields of view (+ margin voxels): outside it there
    is no data, and the splines would only extrapolate"""
    ov = (P['fov_f'] > 0) & (P['fov_m'] > 0)
    idx = np.argwhere(ov)
    lo_i = np.maximum(idx.min(0) - margin, 0)
    hi_i = np.minimum(idx.max(0) + margin + 1, np.array(P['shape']))
    sl = tuple(slice(a, b) for a, b in zip(lo_i, hi_i))
    for k in ('img_f', 'img_m', 'seg_f', 'seg_m', 'fov_f', 'fov_m'):
        if k in P:
            P[k] = P[k][sl]
    T = np.eye(4)
    T[:3, 3] = lo_i                                                     # new crop voxel -> old crop voxel
    P['Af'], P['Am'] = P['Af'] @ T, P['Am'] @ T
    P['shape'] = tuple(int(b - a) for a, b in zip(lo_i, hi_i))
    P['crop'] = sl
    return P
