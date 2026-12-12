"""
Out-of-domain evaluation on the pair caches: landmark TRE (mm), folding, and label overlap after warping:
  liverDIR / DIR-QA (abdomen, 2 mm): register on the overlap of both fields of view; organ Dice against
                                     TotalSegmentator and AbdomenCTCT-nnU-Net labels
  COPD (thorax, 1.2 mm):             ConvexAdam lung fill before the descriptors; lung Dice

Paper settings:
  python evaluation/eval_cache.py --dataset liverdir --model runs/A/model.pth
  python evaluation/eval_cache.py --dataset copd --model mind --steps 6,6,6,4,4,4 --extra_levels 8:4 6:4 4:3
  python evaluation/eval_cache.py --dataset copd --model runs/lung/model.pth --steps 6,6,6,4,4,4,4,4 --extra_levels 4:3
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mindset import paths
from mindset.data import cache
from mindset.evaluation import point_tre, folding, external_organ_dice, warp_labels, binary_dice
from mindset.features import lung_fill
from mindset.registration import register
from evaluation.eval_abdomen import add_model_args, model_and_config

DATASETS = {'liverdir': dict(cases='1-40', thorax=False), 'dirqa': dict(cases='1-30', thorax=False),
            'copd': dict(cases='1-10', thorax=True)}


def parse_cases(s):
    out = []
    for part in s.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--cases', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    dev = 'cuda'
    ds = DATASETS[a.dataset]
    model, cfg = model_and_config(a, dev)
    print('levels', cfg.levels, flush=True)
    R = []
    for c in parse_cases(a.cases or ds['cases']):
        P = cache.load(f'{paths.CACHES[a.dataset]}/case{c}.npz')
        if ds['thorax']:
            img_f, img_m = lung_fill(P['img_f'], P['seg_f'] > 0), lung_fill(P['img_m'], P['seg_m'] > 0)
        else:
            P = cache.crop_overlap(P)
            img_f, img_m = P['img_f'], P['img_m']
        t0 = time.time()
        u = register(model, cfg, img_f, img_m, P['s'], dev, ic=a.ic)
        torch.cuda.synchronize()
        e, e0 = point_tre(P, u)
        r = dict(case=c, n=len(e), tre0=float(e0.mean()), tre=float(e.mean()), tre_p90=float(np.percentile(e, 90)),
                 time=time.time() - t0, tre_lm=e.tolist(), **folding(u))
        if ds['thorax']:
            r.update(lung0=binary_dice(P['seg_f'] > 0, P['seg_m'] > 0),
                     lung=binary_dice(P['seg_f'] > 0, warp_labels(P['seg_m'], u) > 0))
        else:
            r['organ_dice'] = external_organ_dice(P, u, c, {'ts': paths.CACHES[a.dataset],
                                                             'nnunet': paths.CACHES[a.dataset + '_nnunet']})
        R.append(r)
        print(f"case {c:2d}  TRE {r['tre0']:5.2f} -> {r['tre']:5.2f} mm (p90 {r['tre_p90']:5.2f})  fold {r['fold']:.3f}%  "
              f"{r['time']:.1f}s", flush=True)
    e = np.concatenate([r['tre_lm'] for r in R])
    g = dict(tre0=float(np.mean([r['tre0'] for r in R])), tre=float(np.mean([r['tre'] for r in R])),
             tre_median=float(np.median(e)), tre_p90=float(np.mean([r['tre_p90'] for r in R])),
             gt10=float((e > 10).mean() * 100), fold=float(np.mean([r['fold'] for r in R])),
             time=float(np.mean([r['time'] for r in R])))
    if ds['thorax']:
        g.update(lung0=float(np.mean([r['lung0'] for r in R])), lung=float(np.mean([r['lung'] for r in R])))
    else:
        for ref in ('ts', 'nnunet'):
            g[f'organ_dice_{ref}'] = float(100 * np.mean([np.mean(list(r['organ_dice'][ref].values())) for r in R]))
    print(f"\nMEAN ({len(R)} pairs): TRE {g['tre0']:.2f} -> {g['tre']:.2f} mm (median {g['tre_median']:.2f}, p90 "
          f"{g['tre_p90']:.2f}, >10 mm {g['gt10']:.1f}%)  fold {g['fold']:.3f}%  " +
          (f"lung Dice {g['lung0']:.3f} -> {g['lung']:.3f}" if ds['thorax'] else
           f"organ Dice nnU-Net {g['organ_dice_nnunet']:.1f} TS {g['organ_dice_ts']:.1f}") + f"  {g['time']:.1f}s/pair")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(args=vars(a), levels=cfg.levels, mean=g, cases=R), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
