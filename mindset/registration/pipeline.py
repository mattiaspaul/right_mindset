"""The registration pipeline shared by all datasets:

    image -> SSC bank (+ HU windows) -> descriptor model -> stage heads
          -> PDD (head 0) -> Gauss-Newton B-spline levels (heads 1..) -> [backward pair + inverse consistency]

Config holds everything except the model: GN levels as 'spacing_mm:steps:lambda[:sigma_mm]' strings, PDD and solver
settings. load_model() restores a trained checkpoint together with its Config (learned per-level lambdas).
"""
import copy
from dataclasses import dataclass, field, asdict
import numpy as np
import torch
from ..features import ssc_bank, intensity_channels
from ..models.descnet import StageDescNet, Mind12, SegResFeat, AnatomixFeat, FusionDescNet, split_stages, TARGET_RMS
from ..toolbox.grid import warp, feat_to_fullres
from ..toolbox.bspline import splines_to_fullres
from .pdd import PDD
from .gauss_newton import gn_register

MIND_LEVELS = ['128:3:1:16', '64:3:1:8', '32:3:1:4', '24:2:1', '16:2:1', '12:2:1']   # untrained MIND-12 reference


@dataclass
class Config:
    levels: list = field(default_factory=lambda: list(MIND_LEVELS))
    pdd: bool = True
    pdd_stride: float = 4
    pdd_radius: int = 6
    pdd_step: float = 1.5
    pdd_mf: float = 1.
    pdd_temp: float = 300.
    pdd_smooth: int = 2
    damping: float = 1e-2
    solver: str = 'auto'                                               # 'chol', 'cg' or 'auto'

    def gn_levels(self, feat_mm, lams=None):
        """level dicts in feature voxels; lams: optional tensors overriding the lambdas (training)"""
        out = []
        for i, s in enumerate(self.levels):
            sp, st, lam, sig = (s.split(':') + ['0'])[:4]
            out.append(dict(spacing=float(sp) / feat_mm, steps=int(st), lam=float(lam) if lams is None else lams[i],
                            sigma=float(sig) / feat_mm, damping=self.damping, solver=self.solver))
        return out

    def make_pdd(self, dev):
        return PDD(self.pdd_stride, self.pdd_radius, self.pdd_step, self.pdd_mf, self.pdd_temp, self.pdd_smooth).to(dev)

    def modified(self, steps=None, lam=None, extra_levels=None):
        """copy with overridden steps per level (list), a common lambda, and extra finer levels 'spacing:steps'
        appended with the finest lambda (the finest stage head serves them)"""
        c = copy.deepcopy(self)
        lv = [s.split(':') for s in c.levels]
        for i, p in enumerate(lv):
            if steps is not None and i < len(steps):
                p[1] = str(steps[i])
            if lam is not None:
                p[2] = f'{lam:g}'
        lv += [e.split(':')[:2] + [lv[-1][2]] for e in (extra_levels or [])]
        c.levels = [':'.join(p) for p in lv]
        return c


FORMAT = 'mindset/1'


def architecture(net):
    """constructor arguments of a descriptor model (stored in compact checkpoints)"""
    if isinstance(net, SegResFeat):
        return dict(kind='segresnet', d=net.d, norm=net.norm, init_filters=net.init_filters)
    if isinstance(net, Mind12):
        return dict(kind='mind12')
    if isinstance(net, FusionDescNet):
        return dict(kind='fusion', K=net.K_bank, S=net.S, d=net.d, hidden=net.hidden, norm=net.norm, film=net.enc is not None,
                    enc_widths=list(net.enc_widths), lora=net.anx.lora, lora_alpha=net.anx.lora_alpha, variant=net.anx.variant)
    if isinstance(net, AnatomixFeat):
        a = dict(kind='anatomix', d=net.d, norm=net.norm, variant=net.variant)
        return dict(a, lora=net.lora, lora_alpha=net.lora_alpha) if getattr(net, 'lora', 0) else a
    a = dict(kind='stage', K=net.K, S=net.S, d=net.d, hidden=net.hidden, norm=net.norm, film=net.enc is not None,
             enc_widths=list(net.enc_widths))
    if getattr(net, 'regw', None) is not None:
        a['regw'] = True
    return a


def build_model(arch, scale, pretrained=False):
    a = dict(arch)
    kind = a.pop('kind')
    if kind == 'mind12':
        return Mind12()
    if kind == 'anatomix':
        return AnatomixFeat(scale=scale, pretrained=pretrained, **a)
    if kind == 'fusion':
        return FusionDescNet(scale=scale, pretrained=pretrained, **a)
    return SegResFeat(scale=scale, **a) if kind == 'segresnet' else StageDescNet(scale=scale, **a)


FROZEN_KEY = '.base.'                                                # conv-LoRA: frozen pretrained conv inside LoRAConv3d


def frozen_keys(net):
    """state-dict keys of the frozen pretrained backbone convolutions of conv-LoRA models (empty otherwise)"""
    return sorted(k for k in net.state_dict() if 'backbone.' in k and FROZEN_KEY in k)


def frozen_hash(sd, keys):
    """SHA-256 over the frozen tensors (sorted keys, float32 bytes): identifies the released pretrained weights"""
    import hashlib
    h = hashlib.sha256()
    for k in keys:
        h.update(k.encode()); h.update(sd[k].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_model(path, net, cfg, lams=None, meta=None, slim=True):
    """compact checkpoint (format mindset/1): architecture, weights, bank scale and the Config with the learned
    per-level lambdas written into its levels (lams: tensor of the current lambdas, else those of cfg.levels).
    meta: dict, free-form provenance (training data, losses, ...).
    slim (conv-LoRA models): leave out the frozen pretrained backbone convolutions (unchanged released weights, ~94M
    parameters) and store their content hash instead; load_model rebuilds them from the released weights and checks
    the hash. Models without frozen pretrained weights are always saved in full."""
    if lams is not None:
        lv = [s.split(':') for s in cfg.levels]
        cfg = copy.deepcopy(cfg)
        cfg.levels = [':'.join(p[:2] + [f'{l:.6g}'] + p[3:]) for p, l in zip(lv, torch.as_tensor(lams).detach().tolist())]
    c = {k: v for k, v in asdict(cfg).items() if k != 'solver'}
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    fk = frozen_keys(net) if slim else []
    frozen = dict(keys=len(fk), sha256=frozen_hash(sd, fk), source=getattr(net, 'variant', None)) if fk else None
    torch.save(dict(format=FORMAT, arch=architecture(net), scale=float(getattr(net, 'scale', 1.)), config=c,
                    net={k: v for k, v in sd.items() if k not in set(fk)}, frozen=frozen, meta=meta or {}), path)


def load_model(path, dev='cuda'):
    """compact checkpoint (save_model) or a research-code checkpoint (net / log_lam / args)
    -> (model in eval mode, Config with the learned lambdas)"""
    ck = torch.load(path, map_location=dev, weights_only=False)
    if ck.get('format') == FORMAT:
        fr = ck.get('frozen')
        net = build_model(ck['arch'], ck['scale'], pretrained=bool(fr))
        if fr:                                                          # slim: backbone from the released weights
            fk, sd = frozen_keys(net), net.state_dict()
            assert len(fk) == fr['keys'] and frozen_hash(sd, fk) == fr['sha256'], \
                f"pretrained {fr['source']} weights differ from those the model was trained with"
            missing, unexpected = net.load_state_dict(ck['net'], strict=False)
            assert not unexpected and sorted(missing) == fk, (missing, unexpected)
        else:
            net.load_state_dict(ck['net'])
        return net.to(dev).eval(), Config(**ck['config'])
    t, sd = ck['args'], ck['net']
    lams = ck['log_lam'].exp().tolist()
    cfg = Config(levels=[':'.join([s.split(':')[0], s.split(':')[1], f'{l:.6g}'] + s.split(':')[3:])
                         for s, l in zip(t['levels'], lams)],
                 **{k: t[k] for k in ('pdd_stride', 'pdd_radius', 'pdd_step', 'pdd_mf', 'pdd_temp', 'pdd_smooth',
                                      'damping') if k in t})
    scale = ck.get('scale') or TARGET_RMS
    if t.get('net') == 'segresnet':
        net = SegResFeat(t['d'], scale, t['norm'])
    else:
        S, K = sd['gate'].shape
        net = StageDescNet(K, S, t['d'], t['hidden'], scale, t['norm'], film=not t.get('no_film', False))
    net.load_state_dict({k: v for k, v in sd.items() if not k.startswith('jf.')})
    return net.to(dev).eval(), cfg


def network_input(model, img, dev):
    """full-res HU image (numpy X, Y, Z) -> model input on the feature grid: SSC bank of model.configs (+ HU windows).
    Dual models (fusion with anatomix): (that bank input, the full-res anatomix input)."""
    H = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None].to(dev)
    if getattr(model, 'dual', False):
        Hc = H.clamp(-450, 450)
        aux = (Hc - Hc.min()) / (Hc.max() - Hc.min()).clamp_min(1e-6)
        x = [ssc_bank(H / 1000., model.configs)] + ([intensity_channels(H)] if getattr(model, 'n_img', 0) else [])
        return torch.cat(x, 1), aux
    if getattr(model, 'fullres', False):                                # anatomix: authors' CT normalisation, full res
        H = H.clamp(-450, 450)
        return (H - H.min()) / (H.max() - H.min()).clamp_min(1e-6)
    x = [ssc_bank(H / 1000., model.configs)] if model.configs else []
    if getattr(model, 'n_img', 0):
        x.append(intensity_channels(H))
    return torch.cat(x, 1)


def inverse_consistent(u, v, iters=15):
    """ConvexAdam-style symmetrisation of the forward u (fixed x <-> moving x + u(x)) and backward v fields (same
    grid, voxel units): iteratively u, v <- 0.5 (u - v(x + u)), 0.5 (v - u(y + v)); differentiable"""
    for _ in range(iters):
        u, v = 0.5 * (u - warp(v, u)), 0.5 * (v - warp(u, v))
    return u, v


def register_descriptors(Df, Dm, model, cfg, shape, feat_mm, mask_f=None, mask_m=None, reg_logw=None):
    """descriptor outputs of fixed / moving -> full-res displacement (1, 3, X, Y, Z) (PDD + GN, one direction)"""
    levels = cfg.gn_levels(feat_mm)
    (Pf, Lf), (Pm, Lm) = split_stages(Df, model, len(levels)), split_stages(Dm, model, len(levels))
    u0 = cfg.make_pdd(Df.device).register(Pf, Pm)[0] if cfg.pdd else None
    lv, _ = gn_register(Lf, Lm, levels, u0=u0, mask_f=mask_f, mask_m=mask_m, reg_logw=reg_logw)
    u = splines_to_fullres(lv, shape)
    return u + feat_to_fullres(u0, shape) if u0 is not None else u


@torch.no_grad()
def register(model, cfg, img_f, img_m, spacing, dev='cuda', ic=15, mask_f=None, mask_m=None):
    """full-res HU images (numpy, same grid, isotropic `spacing` mm) -> displacement (1, 3, X, Y, Z) in full-res
    voxels (fixed x <-> moving x + u(x)); ic > 0: also moving -> fixed and inverse consistency with ic iterations.
    mask_f / mask_m: optional data-term masks on the feature grid (1, 1, ...)."""
    xf, xm = network_input(model, img_f, dev), network_input(model, img_m, dev)
    Df, Dm = model(xf), model(xm)
    rw = getattr(model, 'regw', None)                                   # option c: weights from the fixed image
    hf, hm = (rw(xf), rw(xm)) if rw is not None else (None, None)
    shape, feat_mm = img_f.shape, 2 * spacing
    u = register_descriptors(Df, Dm, model, cfg, shape, feat_mm, mask_f, mask_m, hf)
    if ic:
        v = register_descriptors(Dm, Df, model, cfg, shape, feat_mm, mask_m, mask_f, hm)
        u, _ = inverse_consistent(u, v, ic)
    return u
