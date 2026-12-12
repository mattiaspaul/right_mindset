"""Evaluation metrics.

AbdomenCTCT (u on the 2 mm image grid, voxel units): Dice of the 13 manual labels (nearest-neighbour warp), TRE of
the TotalSegmentator landmarks (grouped into bone / vessel / organ), folding (% det J <= 0) and std(log det J).
Caches (u on the crop grid): landmark TRE via the crop -> world maps, organ / lung Dice of warped labels.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from ..toolbox.grid import warp, jacobian_det
from ..data.abdomenctct import LABELS, SPACING

# ---------------------------------------------------------------------------------------------------- deformation
def folding(u):
    jd = jacobian_det(u)
    return dict(fold=float((jd <= 0).float().mean() * 100), sdlogj=float(jd.clamp(1e-3, 1e3).log().std()),
                jstd=float(jd.std()))


# ---------------------------------------------------------------------------------------------------- AbdomenCTCT
def landmark_group(name):
    if name in ('aortic_bifurcation', 'ivc_confluence'):
        return 'vessel'
    return 'bone' if name.startswith(('vertebrae', 'sacrum', 'femoral', 'iliac_crest')) else 'organ'


def dice_per_label(a, b, labels=LABELS):
    out = {}
    for l, name in labels.items():
        x, y = a == l, b == l
        if x.any() and y.any():
            out[name] = float(2 * (x & y).sum() / (x.sum() + y.sum()))
    return out


def landmark_tre(Cf, Cm, u):
    """TRE (mm) of the landmarks present in both cases: |p_f + u(p_f) - p_m| * SPACING (u sampled trilinearly)"""
    names = sorted(set(Cf['lm']) & set(Cm['lm']))
    pf = torch.tensor([Cf['lm'][k] for k in names], device=u.device)
    pm = torch.tensor([Cm['lm'][k] for k in names], device=u.device)
    S = torch.tensor(u.shape[2:], device=u.device).float()
    g = (2 * pf / (S - 1) - 1).flip(-1).view(1, -1, 1, 1, 3)
    d = F.grid_sample(u.float(), g, align_corners=True).view(3, -1).t()
    e, e0 = ((pf + d - pm).norm(dim=1) * SPACING).tolist(), ((pf - pm).norm(dim=1) * SPACING).tolist()
    out = dict(tre0=float(np.mean(e0)), tre=float(np.mean(e)), n_lm=len(names), lm=dict(zip(names, e)))
    for grp in ('bone', 'vessel', 'organ'):
        v = [x for k, x in zip(names, e) if landmark_group(k) == grp]
        out[f'tre_{grp}'] = float(np.mean(v)) if v else float('nan')
    return out


def evaluate_abdomen(Cf, Cm, u, **extra):
    """u (1, 3, X, Y, Z) full-res voxels, fixed x <-> moving x + u(x)"""
    dev = u.device
    sf = torch.from_numpy(Cf['seg']).to(dev)
    sm = torch.from_numpy(Cm['seg'])[None, None].float().to(dev)
    sw = warp(sm, u, mode='nearest')[0, 0].byte()
    d0, d1 = dice_per_label(sf, sm[0, 0].byte()), dice_per_label(sf, sw)
    if 'lm' in Cf and 'lm' in Cm:
        extra.update(landmark_tre(Cf, Cm, u))
    f = folding(u)
    return dict(fixed=Cf['case'], moving=Cm['case'], dice0=d0, dice=d1, mdice0=float(np.mean(list(d0.values()))),
                mdice=float(np.mean(list(d1.values()))), fold=f['fold'], sdlogj=f['sdlogj'], **extra)


def summarise_abdomen(R):
    per = {n: float(np.mean([r['dice'][n] for r in R if n in r['dice']])) for n in LABELS.values()}
    keys = [k for k in ('tre0', 'tre', 'tre_bone', 'tre_vessel', 'tre_organ', 'n_lm', 'time') if k in R[0]]
    return dict(mdice0=float(np.mean([r['mdice0'] for r in R])), mdice=float(np.mean([r['mdice'] for r in R])),
                fold=float(np.mean([r['fold'] for r in R])), sdlogj=float(np.mean([r['sdlogj'] for r in R])),
                per_label=per, **{k: float(np.nanmean([r[k] for r in R])) for k in keys})


# ---------------------------------------------------------------------------------------------------- caches
def point_tre(P, u):
    """landmark TRE (mm) on a cache pair; u (1, 3, X, Y, Z) crop voxels -> (errors after, errors before)"""
    dev = u.device
    Ai = np.linalg.inv(P['Af'])
    p = P['pf'] @ Ai[:3, :3].T + Ai[:3, 3]
    X, Y, Z = P['shape']
    pt = torch.from_numpy(p).float().to(dev)
    g = (pt.flip(-1) / torch.tensor([Z - 1, Y - 1, X - 1], device=dev) * 2 - 1).view(1, 1, 1, -1, 3)
    d = F.grid_sample(u.float(), g, align_corners=True).view(3, -1).t().cpu().numpy()
    mw = lambda q: q @ P['Am'][:3, :3].T + P['Am'][:3, 3]
    return np.linalg.norm(mw(p + d) - P['pm'], axis=1), np.linalg.norm(mw(p) - P['pm'], axis=1)


def warp_labels(seg_m, u):
    """nearest-neighbour warp of a label volume (numpy) on the crop grid with u (1, 3, X, Y, Z)"""
    s = torch.from_numpy(seg_m.astype(np.float32))[None, None].to(u.device)
    return warp(s, u, mode='nearest', padding='zeros')[0, 0].byte().cpu().numpy()


def binary_dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum()))


TS_ORGANS = {1: 'spleen', 2: 'kidney_r', 3: 'kidney_l', 4: 'gallbladder', 5: 'liver', 6: 'stomach', 7: 'pancreas',
             8: 'adrenal_r', 9: 'adrenal_l', 15: 'esophagus', 18: 'small_bowel', 19: 'duodenum', 20: 'colon', 21: 'bladder'}
NNUNET_ORGANS = {1: 'spleen', 2: 'kidney_r', 3: 'kidney_l', 4: 'gallbladder', 5: 'esophagus', 6: 'liver', 7: 'stomach',
                 8: 'aorta', 9: 'ivc', 10: 'portal_splenic_v', 11: 'pancreas', 12: 'adrenal_r', 13: 'adrenal_l'}


def organ_dice(seg_f, seg_m, u, labels, s):
    """Dice per organ of fixed vs warped moving labels; only organs with a consistent pair are scored (both >= 5 ml,
    volume ratio <= 2), since partial fields of view are frequent"""
    vox_ml = s ** 3 / 1000
    seg_w = warp_labels(seg_m, u)
    out = {}
    for l, name in labels.items():
        vf, vm = (seg_f == l).sum() * vox_ml, (seg_m == l).sum() * vox_ml
        if min(vf, vm) < 5 or max(vf, vm) / min(vf, vm) > 2:
            continue
        out[name] = binary_dice(seg_f == l, seg_w == l)
    return out


def external_organ_dice(P, u, case, refs):
    """organ Dice against both automatic references: refs = {'ts': cache dir, 'nnunet': cache dir}"""
    out = {}
    for name, d in refs.items():
        fn = f'{d}/case{case}.npz'
        if os.path.exists(fn):
            z = np.load(fn)
            sl = P.get('crop', ...)
            out[name] = organ_dice(z['seg_f'][sl], z['seg_m'][sl], u, TS_ORGANS if name == 'ts' else NNUNET_ORGANS, P['s'])
    return out
