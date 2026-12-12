"""
Meta-learning the stage-wise descriptor on AbdomenCTCT (cases 1-20, all 380 ordered pairs): the descriptor network is
trained *through* PDD and all Gauss-Newton levels (adjoint solves), together with the per-level lambdas.

Loss per pair:  w_dice (1 - soft Dice of the 13 warped labels)          final field
              + w_nll  non-local label loss on the PDD distribution     discrete stage, labels weighted 1/sqrt(freq)
              + w_fold mean negative Jacobian determinant
  unsupervised variant (paper baseline B2): w_dice = w_nll = 0, + w_nl non-local MIND loss + w_mind MIND SSD

Paper models:
  A GN-only:      --init none --w_nll 0 --seed 0   (no PDD, Dice + folding; weights/abdomen_A_gnonly.pth)
  A with PDD (v1, ablation): defaults, --levels 128:3:3:16 64:3:3:8 32:3:3:4 24:2:3 16:2:3 12:2:3
  B2 (unsup.):    --w_dice 0 --w_nll 0 --w_nl 1 --w_mind 1 --w_fold 1 --levels 128:3:1:16 64:3:1:8 32:3:1:4 24:2:1
  D (SegResNet):  --net segresnet --levels 128:3:1:16 64:3:1:8 32:3:1:4 24:2:1
  anatomix:       --net anatomix (full fine-tuning, backbone lr x0.1) or --net anatomix --lora 16 (frozen + conv-LoRA)
  ablation (differentiable ConvexAdam initialisation): --init convex [--no_gn]
  ablation, fixed MIND-12 with learned lambdas only (GN only): --net mind --init none --w_nll 0
  fusion (end to end): --net fusion --lora 16 --init none --w_nll 0   (stage heads over [SSC bank ; anatomix-dev + LoRA])

usage: python training/train_abdomen.py --out runs/A
"""
import argparse, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mindset.data import abdomenctct as abd
from mindset.features import ssc_bank, BANK, MIND12
from mindset.models import StageDescNet, SegResFeat, AnatomixFeat, Mind12, FusionDescNet, split_stages
from mindset.registration import Config, save_model, network_input, gn_register
from mindset.registration.softconvex import SoftConvex
from mindset.toolbox import warp
from mindset import losses

ap = argparse.ArgumentParser()
ap.add_argument('--net', default='stage', choices=['stage', 'segresnet', 'anatomix', 'mind', 'fusion'],
                help="'mind': fixed MIND-12, only the per-level lambdas train (ablation)")
ap.add_argument('--lam_lr_mult', type=float, default=None, help='lr multiplier of the log-lambdas (default 1; 10 with --net mind, '
                'as in train_lung.py)')
ap.add_argument('--backbone_lr_mult', type=float, default=0.1, help='--net anatomix: lr multiplier of the pretrained backbone')
ap.add_argument('--lora', type=int, default=0, help='--net anatomix: rank of a conv-LoRA update in every backbone conv '
                '(backbone frozen); 0 = full fine-tuning')
ap.add_argument('--lora_alpha', type=float, default=None, help='LoRA scaling alpha (update scaled by alpha / rank; default = rank)')
ap.add_argument('--lora_lr_mult', type=float, default=1., help='lr multiplier of the LoRA parameters')
ap.add_argument('--levels', nargs='+', default=['128:3:3:16', '64:3:3:8', '32:3:3:4', '24:2:3', '16:2:3', '12:2:3'],
                help="GN levels 'spacing_mm:steps:lambda[:sigma_mm]' (lambda: initial value)")
ap.add_argument('--learn_lam', action='store_true', default=True)
ap.add_argument('--fixed_lam', dest='learn_lam', action='store_false')
ap.add_argument('--w_dice', type=float, default=1.)
ap.add_argument('--w_nll', type=float, default=1.)
ap.add_argument('--w_fold', type=float, default=10.)
ap.add_argument('--w_nl', type=float, default=0.)
ap.add_argument('--w_mind', type=float, default=0.)
ap.add_argument('--targets', nargs='+', default=['2,1', '3,2'], help='SSC configs (dilation,radius) used as MIND targets')
ap.add_argument('--d', type=int, default=16)
ap.add_argument('--hidden', type=int, default=32)
ap.add_argument('--iters', type=int, default=300)
ap.add_argument('--accum', type=int, default=4)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--enc_lr_mult', type=float, default=0.3)
ap.add_argument('--init', default='pdd', choices=['pdd', 'convex', 'none'], help='none: ablation without PDD (GN from the identity; needs --w_nll 0)')
ap.add_argument('--no_gn', action='store_true', help='--init convex: train through the initialisation only')
ap.add_argument('--cvx_temp', type=float, default=30., help='--init convex: softmin temperature')
ap.add_argument('--save_every', type=int, default=100)
ap.add_argument('--no_film', action='store_true', help='stage net without the FiLM context encoder (bank-only 1x1 MLP)')
ap.add_argument('--enc_widths', default='24,32,48,64', help='channel widths of the FiLM context encoder')
ap.add_argument('--aug', action='store_true', help='geometric augmentation: independent random affine per scan '
                '(rotation, anisotropic scale, shift) and random crops (independent offsets = different FOVs)')
ap.add_argument('--aug_rot', type=float, default=10., help='max rotation per axis (degrees)')
ap.add_argument('--aug_scale', type=float, default=0.15, help='max relative scale change per axis')
ap.add_argument('--aug_shift', type=float, default=0.08, help='max shift per axis (fraction of the extent)')
ap.add_argument('--aug_crop', type=float, default=0.7, help='minimum crop size per axis (fraction of the extent)')
ap.add_argument('--regw', action='store_true', help='option c: spatially varying bending energy, weights from a small '
                'head on the fixed image (RegWeightNet), trained through the adjoint GN')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
dev = 'cuda'
cfg = Config(levels=a.levels)
levels = cfg.gn_levels(2 * abd.SPACING)
C = {c: abd.load_case(c) for c in abd.TRAIN}
pairs = [(f, m) for f in abd.TRAIN for m in abd.TRAIN if f != m]
H = lambda c: torch.from_numpy(C[c]['img'])[None, None].to(dev)

with torch.no_grad():                                                   # MIND-12 descriptor scale (training cases)
    mi = BANK.index(MIND12)
    scale = float(torch.stack([ssc_bank(H(c) / 1000.)[:, 12 * mi:12 * mi + 12].pow(2).mean().sqrt()
                               for c in abd.TRAIN[:6]]).mean())
    SL = {c: losses.soft_labels(C[c]['seg'], abd.LABELS, dev) for c in abd.TRAIN}
    lw = losses.label_weights(list(SL.values()))
net = (StageDescNet(12 * len(BANK), 1 + len(levels), a.d, a.hidden, scale, film=not a.no_film,
                    enc_widths=[int(w) for w in a.enc_widths.split(',')], regw=a.regw) if a.net == 'stage'
       else FusionDescNet(12 * len(BANK), 1 + len(levels), a.d, a.hidden, scale, film=not a.no_film,
                          enc_widths=[int(w) for w in a.enc_widths.split(',')], lora=a.lora, lora_alpha=a.lora_alpha)
       if a.net == 'fusion'
       else AnatomixFeat(a.d, scale, lora=a.lora, lora_alpha=a.lora_alpha) if a.net == 'anatomix'
       else Mind12() if a.net == 'mind' else SegResFeat(a.d, scale)).to(dev)
lam_mult = a.lam_lr_mult if a.lam_lr_mult is not None else (10. if a.net == 'mind' else 1.)
log_lam = nn.Parameter(torch.tensor([math.log(lv['lam']) for lv in levels], device=dev))
enc = list(net.enc.parameters()) if getattr(net, 'enc', None) is not None else []
bbm = net.anx.backbone if a.net == 'fusion' else getattr(net, 'backbone', None)
bb_all = list(bbm.parameters()) if bbm is not None else []
bb = [p for p in bb_all if p.requires_grad]                             # with --lora: only the LoRA updates
skip = {id(q) for q in enc + bb_all}
groups = [dict(params=[p for p in net.parameters() if id(p) not in skip], lr=a.lr)]
groups += [dict(params=enc, lr=a.lr * a.enc_lr_mult)] if enc else []
groups += [dict(params=bb, lr=a.lr * (a.lora_lr_mult if a.lora else a.backbone_lr_mult))] if bb else []
groups += [dict(params=[log_lam], lr=a.lr * lam_mult)] if a.learn_lam else []
groups = [g for g in groups if g['params']]
params = [p for g in groups for p in g['params']]
opt = torch.optim.Adam(groups)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
init = cfg.make_pdd(dev) if a.init == 'pdd' else SoftConvex(temp=a.cvx_temp).to(dev) if a.init == 'convex' else None
if a.init == 'none':
    assert not (a.w_nll or a.w_nl or a.no_gn), '--init none: the non-local losses need the PDD distribution'
    cfg.pdd = False
tsel = [BANK.index(tuple(int(x) for x in t.split(','))) for t in a.targets]
print(f'{len(pairs)} training pairs, descriptor scale {scale:.4f}, {sum(p.numel() for p in net.parameters())} '
      f'parameters ({sum(p.numel() for p in net.parameters() if p.requires_grad)} trainable)', flush=True)


def rand_affine():
    """random affine in normalised coordinates: rotations about the three axes, per-axis scale, shift"""
    ang = np.deg2rad(rng.uniform(-a.aug_rot, a.aug_rot, 3))
    R = np.eye(3)
    for ax, t in enumerate(ang):
        i, j = [k for k in range(3) if k != ax]
        r = np.eye(3)
        r[i, i], r[i, j], r[j, i], r[j, j] = np.cos(t), -np.sin(t), np.sin(t), np.cos(t)
        R = R @ r
    A = R @ np.diag(rng.uniform(1 - a.aug_scale, 1 + a.aug_scale, 3))
    return torch.tensor(np.concatenate([A, rng.uniform(-a.aug_shift, a.aug_shift, (3, 1))], 1), dtype=torch.float32,
                        device=dev)[None]


def augmented(c, size):
    """scan c under a random affine, cropped to `size` at a random offset -> (HU tensor, soft labels on the feature
    grid); air (-1000 HU) and background outside the original field of view"""
    hu, seg = H(c), torch.from_numpy(C[c]['seg'].astype(np.int64)).to(dev)
    grid = F.affine_grid(rand_affine(), hu.shape, align_corners=False)
    lo = [int(rng.integers(0, n - s + 1)) for n, s in zip(hu.shape[2:], size)]
    grid = grid[:, lo[0]:lo[0] + size[0], lo[1]:lo[1] + size[1], lo[2]:lo[2] + size[2]]
    img = F.grid_sample(hu + 1000., grid, align_corners=False) - 1000.
    # labels: one nearest-neighbour warp of the label map, then one pooled channel per label (never a full-res
    # 13-channel one-hot: that peaked at > 3 GB per sample and ran out of memory on 16 GB cards)
    s = F.grid_sample(seg[None, None].float(), grid, mode='nearest', align_corners=False)
    del grid
    return img, torch.cat([F.avg_pool3d((s == l).float(), 2) for l in abd.LABELS], 1)


def pair_loss(f, m):
    with torch.no_grad():
        if a.aug:
            size = [int(n * rng.uniform(a.aug_crop, 1.)) // 4 * 4 for n in C[f]['img'].shape]
            (hf, Sf), (hm, Sm) = augmented(f, size), augmented(m, size)
        else:
            hf, hm, Sf, Sm = H(f), H(m), SL[f], SL[m]
        xf, xm = network_input(net, hf[0, 0].cpu().numpy(), dev), network_input(net, hm[0, 0].cpu().numpy(), dev)
        if a.w_nl or a.w_mind:                                          # fixed MIND targets from the bank
            Tf, Tm = (torch.cat([b[:, 12 * k:12 * (k + 1)] for k in tsel], 1)
                      for b in (ssc_bank(hf / 1000.), ssc_bank(hm / 1000.)))
    Ff, Fm = (torch.utils.checkpoint.checkpoint(net, x, use_reentrant=False) for x in (xf, xm))
    (Pf, Lf), (Pm, Lm) = split_stages(Ff, net, len(levels)), split_stages(Fm, net, len(levels))
    u0, (soft, pts) = init.register(Pf, Pm) if init is not None else (None, (None, None))
    lv = [dict(l, lam=log_lam[i].exp()) for i, l in enumerate(levels)]
    hw = torch.utils.checkpoint.checkpoint(net.regw, xf, use_reentrant=False) if a.regw else None
    u = u0 if a.no_gn else gn_register(Lf, Lm, lv, u0=u0, reg_logw=hw)[1]
    dice = losses.soft_dice(Sf, warp(Sm, u))
    fold = losses.fold_penalty(u)
    loss = a.w_dice * (1 - dice) + a.w_fold * fold
    st = dict(dice=dice.item(), fold=fold.item())
    if hw is not None:
        st.update(logw_mean=hw.mean().item(), logw_std=hw.std().item())
    if a.w_nll:
        sw = lw.sqrt().view(1, -1, 1, 1, 1)
        nll = losses.nonlocal_loss(soft, pts, Sf * sw, Sm * sw, init.offsets)
        loss, st['nll'] = loss + a.w_nll * nll, nll.item()
    if a.w_nl:
        nl = losses.nonlocal_loss(soft, pts, Tf, Tm, init.offsets)
        loss, st['nl'] = loss + a.w_nl * nl, nl.item()
    if a.w_mind:
        mi_ = losses.mind_ssd(Tf, Tm, u)
        loss, st['mind'] = loss + a.w_mind * mi_, mi_.item()
    return loss, st


def save():
    save_model(f'{a.out}/model.pth', net, cfg, lams=log_lam.exp(), meta=vars(a))


t0, log = time.time(), []
for it in range(1, a.iters + 1):
    opt.zero_grad(set_to_none=True)
    for i in rng.choice(len(pairs), a.accum, replace=False):
        loss, st = pair_loss(*pairs[i])
        (loss / a.accum).backward()
        log.append(st)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    if it % (1 if a.iters < 10 else 10) == 0:
        last = log[-10 * a.accum:]
        print(f'it {it:4d}  ' + '  '.join(f'{k} {np.mean([r[k] for r in last]):.4f}' for k in last[0]) +
              f'  lam {[round(x, 2) for x in log_lam.exp().tolist()]}  {(time.time() - t0) / it:.1f}s/it  '
              f'mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    if it % a.save_every == 0 or it == a.iters:
        save()
print('DONE', flush=True)
