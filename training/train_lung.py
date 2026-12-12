"""
Training the stage-wise descriptor for lung CT with point supervision: from scratch (--init none, paper model) or
starting from the AbdomenCTCT model, the adapter and per-level lambdas are trained through GN (optionally after PDD) on pre-processed pair caches (ConvexAdam lung fill), with
loss = mean TRE (mm) of corresponding points + w_fold * negative-Jacobian penalty. Pairs can be used in reverse
(--swap p): the expiration scan becomes the fixed image (the crop grid is shared, so only the banks, the crop -> world
maps and the point sets are exchanged). Forward registration only during training (inverse consistency at test).

Paper models (tested on DIR-Lab COPD with evaluation/eval_cache.py):
  GN-only, NLST + EMPIRE10 (paper; weights/lung_gnonly.pth):
                                   --init none --no_pdd --data nlst:100-110 empire10:1,7,8,14,18,20,21,28 --sup kp
                                   --swap 0.5 --iters 200
  with PDD, from abdomen_A (v1):   --data nlst:100-110 empire10:1,7,8,14,18,20,21,28 --sup kp --swap 0.5 --iters 200
  COPD oracle (train = test):      --data copd:1-10 --sup lm --iters 100
  SegResNet, GN only (ablation):   --net segresnet --init none --no_pdd + the NLST + EMPIRE10 arguments above
Data sets are names in mindset.paths.CACHES or cache directories; kp = automatic correspondences (Learn2Reg NLST
keypoints, corrField on EMPIRE10), lm = manual landmarks.

usage: python training/train_lung.py --data nlst:100-110 empire10:1,7,8,14,18,20,21,28 --sup kp --swap 0.5 \
           --iters 200 --out runs/lung
"""
import argparse, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mindset import paths, losses
from mindset.data import cache
from mindset.features import lung_fill
from mindset.models import split_stages
from mindset.models import Mind12, SegResFeat
from mindset.registration import Config, load_model, save_model, network_input, gn_register
from mindset.registration.pipeline import build_model

ap = argparse.ArgumentParser()
ap.add_argument('--init', default=paths.WEIGHTS + '/abdomen_A.pth', help="AbdomenCTCT model, or 'none' (untrained "
                "StageDescNet with the abdomen_A architecture and schedule)")
ap.add_argument('--net', default='stage', choices=['stage', 'mind', 'segresnet'], help="'mind': fixed MIND-12, only the "
                "lambdas train; 'segresnet': SegResNet on the HU windows (as abdomen D), from scratch (--init none)")
ap.add_argument('--data', nargs='+', required=True, help='DATASET:CASES, e.g. nlst:100-110 (or a cache directory)')
ap.add_argument('--sup', default='kp', choices=['kp', 'lm'], help='supervision: automatic keypoints or landmarks')
ap.add_argument('--swap', type=float, default=0., help='probability of using a pair in reverse direction')
ap.add_argument('--extra_levels', nargs='+', default=['8:2', '6:2'], help='finer levels (spacing_mm:steps)')
ap.add_argument('--lam0', type=float, default=1., help='initial lambda of all levels')
ap.add_argument('--iters', type=int, default=100)
ap.add_argument('--accum', type=int, default=2)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--w_fold', type=float, default=10.)
ap.add_argument('--no_pdd', action='store_true', help='ablation: GN from the identity, no PDD initialisation')
ap.add_argument('--no_film', action='store_true', help='ablation (with --init none): stage net without the FiLM context encoder')
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = 'cuda'
torch.manual_seed(0)
rng = np.random.default_rng(0)


def parse_cases(s):
    out = []
    for part in s.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


# architecture, descriptor scale and GN schedule of abdomen_A (inline, so --init none needs no weight file; the lambdas
# stored with abdomen_A are replaced by --lam0 below, the PDD settings are the Config defaults)
A_ARCH = dict(kind='stage', K=120, S=7, d=16, hidden=32, norm='voxel', film=True)
A_SCALE = 0.6713115572929382
A_LEVELS = ['128:3:3:16', '64:3:3:8', '32:3:3:4', '24:2:3', '16:2:3', '12:2:3']
assert a.net != 'segresnet' or a.init == 'none', '--net segresnet trains from scratch: use --init none'
assert not a.no_film or a.init == 'none', '--no_film builds a new model: use --init none'
if a.init == 'none' or a.net == 'mind':                                 # schedule / architecture of abdomen_A
    net = (Mind12() if a.net == 'mind' else SegResFeat(A_ARCH['d'], A_SCALE) if a.net == 'segresnet'
           else build_model(dict(A_ARCH, film=not a.no_film), A_SCALE))
    net, cfg = net.to(dev), Config(levels=list(A_LEVELS))
else:
    net, cfg = load_model(a.init, dev)
cfg = cfg.modified(lam=a.lam0, extra_levels=a.extra_levels)
cfg.solver = 'cg'
pdd = None if a.no_pdd else cfg.make_pdd(dev)
if a.no_pdd:
    cfg.pdd = False
log_lam = nn.Parameter(torch.full((len(cfg.levels),), math.log(a.lam0), device=dev))
net.train()
opt = torch.optim.Adam(([dict(params=list(net.parameters()), lr=a.lr)] if list(net.parameters()) else []) +
                       [dict(params=[log_lam], lr=a.lr * 10)])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
print(f'levels {cfg.levels}, {sum(q.numel() for q in net.parameters())} parameters', flush=True)

D, pairs = {}, []
for spec in a.data:
    name, cs = spec.rsplit(':', 1)
    d = paths.CACHES.get(name, name)
    for c in parse_cases(cs):
        P = cache.load(f'{d}/case{c}.npz', points=a.sup)
        with torch.no_grad():
            B = [network_input(net, lung_fill(P[f'img_{k}'], P[f'seg_{k}'] > 0), dev).half().cpu() for k in 'fm']
        T = lambda x: torch.from_numpy(np.asarray(x)).float().to(dev)
        D[(d, c)] = dict(B=B, pf=T(P['pf']), pm=T(P['pm']), Af=T(P['Af']), Am=T(P['Am']), feat_mm=2 * P['s'])
        pairs.append((d, c))
        print(f'{name} case {c}: input {tuple(B[0].shape)}, {len(P["pf"])} supervision points', flush=True)


def pair_loss(key, swap=False):
    d = D[key]
    Bf, Bm = d['B'][::-1] if swap else d['B']
    Af, Am = (d['Am'], d['Af']) if swap else (d['Af'], d['Am'])
    pf, pm = (d['pm'], d['pf']) if swap else (d['pf'], d['pm'])
    levels = cfg.gn_levels(d['feat_mm'], lams=log_lam.exp())
    Ff, Fm = (torch.utils.checkpoint.checkpoint(net, b.to(dev).float(), use_reentrant=False) for b in (Bf, Bm))
    (Pf, Lf), (Pm, Lm) = split_stages(Ff, net, len(levels)), split_stages(Fm, net, len(levels))
    u0 = pdd.register(Pf, Pm)[0] if pdd is not None else None
    u = gn_register(Lf, Lm, levels, u0=u0)[1]
    tre, fold = losses.point_loss(u, pf, pm, Af, Am), losses.fold_penalty(u)
    return tre + a.w_fold * fold, tre.item(), fold.item()


def save():
    save_model(f'{a.out}/model.pth', net, cfg, lams=log_lam.exp(), meta=vars(a))


t0, log = time.time(), []
for it in range(1, a.iters + 1):
    opt.zero_grad(set_to_none=True)
    for i in rng.choice(len(pairs), a.accum, replace=False):
        loss, tre, fold = pair_loss(pairs[i], rng.random() < a.swap)
        (loss / a.accum).backward()
        log.append((tre, fold))
    torch.nn.utils.clip_grad_norm_(list(net.parameters()) + [log_lam], 1.0)
    opt.step()
    sched.step()
    if it % 5 == 0:
        r = np.array(log[-5 * a.accum:])
        print(f'it {it:4d}  train TRE {r[:, 0].mean():.3f} mm  fold {r[:, 1].mean():.5f}  lam '
              f'{[round(x, 2) for x in log_lam.exp().tolist()]}  {(time.time() - t0) / it:.1f}s/it  '
              f'mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    if it % 25 == 0 or it == a.iters:
        save()
print('DONE', flush=True)
