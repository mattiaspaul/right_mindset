"""
AbdomenCTCT test evaluation: all 90 ordered pairs of cases 21-30, label Dice (13 organs), TotalSegmentator landmark
TRE (bone / vessel / organ), folding, std(log det J), run time. Inverse consistency (15 iterations) as in the paper.

usage: python evaluation/eval_abdomen.py --model runs/A/model.pth --out results/A_abdomen.json
       python evaluation/eval_abdomen.py --model mind --lam 1 --out results/mind12_abdomen.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mindset.data import abdomenctct as abd
from mindset.evaluation import evaluate_abdomen, summarise_abdomen
from mindset.models import Mind120, Mind12, AnatomixRaw, ConcatDesc
from mindset.registration import Config, load_model, register


def model_and_config(a, dev):
    """--model checkpoint | 'mind' (6 levels, lambda --lam) with optional overrides of steps / lambda / extra levels"""
    if a.model.startswith('concat:'):                                   # zero-training late fusion: concat:<stage>+<anatomix>
        (ma, cfg), (mb, _) = (load_model(p, dev) for p in a.model[7:].split('+'))
        model = ConcatDesc(ma, mb).eval()                               # lambdas of the first (stage) model
    else:
        model, cfg = ((Mind12(), Config()) if a.model == 'mind' else (Mind120(), Config()) if a.model == 'mind120' else (AnatomixRaw().to(dev).eval(), Config())
                      if a.model == 'anatomix' else load_model(a.model, dev))
    cfg = cfg.modified(steps=[int(s) for s in a.steps.split(',')] if a.steps else None, lam=a.lam,
                       extra_levels=a.extra_levels)
    if getattr(a, 'lam_mult', None):                                    # scale the (learned) lambdas of every level
        cfg.levels = [':'.join(p[:2] + [f'{float(p[2]) * a.lam_mult:g}'] + p[3:]) for p in (l.split(':') for l in cfg.levels)]
    cfg.solver = a.solver
    if getattr(a, 'no_pdd', False):                                     # ablation: GN from the identity, no PDD initialisation
        cfg.pdd = False
    return model, cfg


def add_model_args(ap):
    ap.add_argument('--model', required=True, help="checkpoint, 'mind' (untrained MIND-12), 'anatomix' (zero-shot "
                    "anatomix-dev features, frozen) or 'concat:<stage ckpt>+<anatomix ckpt>' (late fusion, no training)")
    ap.add_argument('--lam_mult', type=float, default=None, help='multiply the lambda of every level (after --lam)')
    ap.add_argument('--steps', default=None, help='GN steps per level, comma separated (default: as trained)')
    ap.add_argument('--lam', type=float, default=None, help='common lambda for all levels (default: learned / 1)')
    ap.add_argument('--extra_levels', nargs='+', default=None, help="finer levels 'spacing_mm:steps' appended")
    ap.add_argument('--solver', default='cg', choices=['chol', 'cg', 'auto'])
    ap.add_argument('--ic', type=int, default=15, help='inverse-consistency iterations (0: forward only)')
    ap.add_argument('--no_pdd', action='store_true', help='ablation: skip the PDD initialisation at test time')


def main():
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument('--pairs', type=int, default=0, help='first n test pairs only (0: all 90)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    dev = 'cuda'
    model, cfg = model_and_config(a, dev)
    print('levels', cfg.levels, flush=True)
    C = {c: abd.load_case(c) for c in abd.TEST}
    R = []
    for f, m in abd.TEST_PAIRS[:a.pairs or None]:
        t0 = time.time()
        u = register(model, cfg, C[f]['img'], C[m]['img'], abd.SPACING, dev, ic=a.ic)
        torch.cuda.synchronize()
        r = evaluate_abdomen(C[f], C[m], u, time=time.time() - t0)
        R.append(r)
        print(f"{f:2d}<-{m:2d}  Dice {r['mdice0']:.3f} -> {r['mdice']:.3f}  TRE {r['tre0']:.1f} -> {r['tre']:.1f} mm  "
              f"fold {r['fold']:.3f}%  {r['time']:.1f}s", flush=True)
    g = summarise_abdomen(R)
    print(f"\nMEAN ({len(R)} pairs): Dice {g['mdice0']:.4f} -> {g['mdice']:.4f}  fold {g['fold']:.3f}%  sdlogj "
          f"{g['sdlogj']:.3f}\nTRE {g['tre0']:.2f} -> {g['tre']:.2f} mm (bone {g['tre_bone']:.2f}, vessel "
          f"{g['tre_vessel']:.2f}, organ {g['tre_organ']:.2f}; {g['n_lm']:.1f} landmarks/pair)  {g['time']:.1f}s/pair")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(args=vars(a), levels=cfg.levels, mean=g, pairs=R), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
