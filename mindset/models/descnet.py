"""Descriptor models. Every model maps the network input on the feature grid (SSC bank channels for `configs`,
followed by `n_img` windowed-HU channels) to S stacked descriptor heads of d channels: head 0 drives PDD, heads 1..
the Gauss-Newton levels (split_stages). Attributes used by the pipeline: configs, n_img, S.

* StageDescNet ("the right MIND set"): per stage a gated 1x1x1 MLP over the 120-channel SSC bank, FiLM-modulated by
  one shared Siamese context encoder (sees one image at a time, HU windows + bank, receptive field > 300 mm);
  per-voxel descriptor norm fixed to the MIND-12 scale, so the network changes *what* is matched, not its weight.
* Mind12: fixed MIND-SSC (dilation 2, radius 1), the untrained reference.
* SegResFeat: supervised ceiling, a MONAI SegResNet on the HU windows (no bank prior).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..features import BANK, MIND12, HU_WINDOWS

TARGET_RMS = 0.6713                                                     # MIND-12 descriptor RMS (AbdomenCTCT training)


def _block(cin, cout, stride):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride=stride, padding=1), nn.GELU(),
                         nn.Conv3d(cout, cout, 3, padding=1), nn.GELU())


class ContextEncoder(nn.Module):
    """feature grid -> x2 pooled input -> 3 strided stages -> decoder with skips -> tanh-bounded (gamma, beta),
    trilinearly upsampled to the feature grid; zero-initialised output (untrained FiLM is the identity)"""

    def __init__(self, cin, hidden, widths=(24, 32, 48, 64), gmax=1., bmax=1.):
        super().__init__()
        w0, w1, w2, w3 = widths
        self.gmax, self.bmax = gmax, bmax
        self.inp = nn.Sequential(nn.Conv3d(cin, w0, 1), nn.GELU(), nn.Conv3d(w0, w0, 3, padding=1), nn.GELU())
        self.d1, self.d2, self.d3 = _block(w0, w1, 2), _block(w1, w2, 2), _block(w2, w3, 2)
        self.u2 = _block(w3 + w2, w2, 1)
        self.u1 = _block(w2 + w1, w1, 1)
        self.out = nn.Conv3d(w1, 2 * hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        up = lambda v, ref: F.interpolate(v, size=ref.shape[2:], mode='trilinear', align_corners=False)
        x0 = self.inp(F.avg_pool3d(x, 2, ceil_mode=True))
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        y2 = self.u2(torch.cat((up(x3, x2), x2), 1))
        y1 = self.u1(torch.cat((up(y2, x1), x1), 1))
        g, b = F.interpolate(self.out(y1), size=x.shape[2:], mode='trilinear', align_corners=False).chunk(2, 1)
        return self.gmax * torch.tanh(g), self.bmax * torch.tanh(b)


class RegWeightNet(nn.Module):
    """log-weight map of a spatially varying bending energy (option c): two 3^3 convolutions over the network input
    (SSC bank + HU windows) on the feature grid, output 2 tanh(.) (weights exp in [0.14, 7.4]); zero-initialised last
    layer, so training starts from the uniform regularisation"""

    def __init__(self, cin, width=16):
        super().__init__()
        self.c1, self.c2 = nn.Conv3d(cin, width, 3, padding=1), nn.Conv3d(width, width, 3, padding=1)
        self.out = nn.Conv3d(width, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return 2 * torch.tanh(self.out(F.gelu(self.c2(F.gelu(self.c1(x))))))


class StageDescNet(nn.Module):
    """S gated 1x1 MLP heads over the shared SSC bank, FiLM-modulated by one shared context encoder.
    forward: (1, K + n_img, ...) -> (1, S * d, ...), each stage normalised separately"""
    configs = BANK

    def __init__(self, K=120, S=7, d=16, hidden=32, scale=TARGET_RMS, norm='voxel', film=True,
                 enc_widths=(24, 32, 48, 64), regw=False):
        super().__init__()
        self.K, self.S, self.d, self.hidden, self.norm, self.scale = K, S, d, hidden, norm, scale
        self.n_img = len(HU_WINDOWS) if film else 0
        self.gate = nn.Parameter(torch.ones(S, K))
        self.l1 = nn.Conv3d(K, S * hidden, 1)
        self.l2 = nn.Conv3d(S * hidden, S * d, 1, groups=S)
        self.enc_widths = tuple(enc_widths)
        self.enc = ContextEncoder(K + self.n_img, S * hidden, self.enc_widths) if film else None
        self.regw = RegWeightNet(K + self.n_img) if regw else None      # option c: spatially varying regularisation

    def forward(self, x):
        return self.heads(x[:, :self.K], x)

    def heads(self, bank, ctx):
        """bank (1, K, ...) -> stacked stage descriptors; ctx: input of the FiLM context encoder"""
        w = (self.l1.weight.view(self.S, self.hidden, self.K) * self.gate[:, None]).view(-1, self.K, 1, 1, 1)
        h = F.conv3d(bank, w, self.l1.bias)                             # gate folded into the first-layer weights
        if self.enc is not None:
            gamma, beta = self.enc(ctx)
            h = h * (1 + gamma) + beta
        out = self.l2(F.gelu(h)).view(1, self.S, self.d, *bank.shape[2:])
        if self.scale is not None:
            if self.norm == 'voxel':
                out = out * (self.scale * self.d ** 0.5 / out.norm(dim=2, keepdim=True).clamp_min(1e-6))
            else:
                out = out * (self.scale / out.pow(2).mean((2, 3, 4, 5), keepdim=True).sqrt().clamp_min(1e-8))
        return out.view(1, self.S * self.d, *bank.shape[2:])

    def gate_l1(self):
        return self.gate.abs().mean()


class Mind12(nn.Module):
    """fixed MIND-SSC descriptor (input: the MIND-12 block only)"""
    configs, n_img, S = [MIND12], 0, 1

    def forward(self, x):
        return x


class Mind120(nn.Module):
    """fixed, untrained full SSC bank (all 120 channels, 5 dilations x 2 radii), scaled by sqrt(12/120) so that its
    per-voxel energy equals MIND-12 (same lambda meaning); control for 'more input channels' without learning"""
    configs, n_img, S = BANK, 0, 1

    def forward(self, x):
        return x * (12 / x.shape[1]) ** 0.5


class SegResFeat(nn.Module):
    """supervised ceiling: MONAI SegResNet (from scratch) on the HU windows -> d features, normalised like
    StageDescNet (one head shared by all stages)"""
    configs, S = [], 1

    def __init__(self, d=16, scale=TARGET_RMS, norm='voxel', init_filters=16):
        super().__init__()
        from monai.networks.nets import SegResNet
        self.d, self.init_filters = d, init_filters
        self.norm, self.scale, self.n_img = norm, scale, len(HU_WINDOWS)
        self.net = SegResNet(3, init_filters, self.n_img, d)

    def forward(self, x):
        s = [-(-n // 8) * 8 for n in x.shape[2:]]                     # pad to a multiple of 8 (3 downsamplings)
        out = self.net(F.pad(x, [p for n, m in zip(x.shape[:1:-1], s[::-1]) for p in (0, m - n)]))
        out = out[..., :x.shape[2], :x.shape[3], :x.shape[4]]
        if self.norm == 'voxel':
            return out * (self.scale * out.shape[1] ** 0.5 / out.norm(dim=1, keepdim=True).clamp_min(1e-6))
        return out * (self.scale / out.pow(2).mean().sqrt().clamp_min(1e-8))

    def gate_l1(self):
        return torch.zeros((), device=next(self.parameters()).device)


def split_stages(Fx, model, n_levels):
    """model output -> (PDD descriptors, [GN descriptors per level]). Single-head models share one descriptor; with
    more GN levels than trained heads, the finest head serves the extra (finer) levels."""
    S = getattr(model, 'S', 1)
    if S == 1:
        return Fx, [Fx] * n_levels
    parts = Fx.chunk(S, 1)
    assert S <= 1 + n_levels, f'{S} stage heads for {n_levels} GN levels'
    return parts[0], list(parts[1:]) + [parts[-1]] * (1 + n_levels - S)


class LoRAConv3d(nn.Module):
    """conv-LoRA: a frozen conv W plus a low-rank update  W x + (alpha / r) * U(D(x)), D a conv with W's kernel, stride,
    padding and padding mode (in -> r channels), U a 1x1x1 conv (r -> out), zero-initialised so training starts at W"""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.s = base, alpha / r
        self.down = nn.Conv3d(base.in_channels, r, base.kernel_size, base.stride, base.padding, base.dilation,
                              bias=False, padding_mode=base.padding_mode)
        self.up = nn.Conv3d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.s * self.up(self.down(x))


class AnatomixFeat(nn.Module):
    """anatomix foundation U-Net (Dey et al., ICLR 2025), initialised from the released weights and FINE-TUNED, + a 1x1 head
    -> d descriptor channels on the feature grid (one head for all stages, normalised like SegResFeat).
    Input: full-res HU clipped to [-450, 450] and min-max scaled (the authors' CT pre-processing), (1, 1, X, Y, Z).
    Backbone features are L2-normalised per voxel and average-pooled by 2 (as the frozen anatomix experiments)."""
    configs, S, n_img, fullres = [], 1, 0, True

    def __init__(self, d=16, scale=TARGET_RMS, norm='voxel', variant='anatomix-dev', pretrained=True, lora=0, lora_alpha=None):
        super().__init__()
        import os, sys
        sys.path.insert(0, os.environ.get('MINDSET_ANATOMIX', os.path.expanduser('~/anatomix')))   # anatomix repo (code)
        from anatomix.model.load_from_hf import load_from_hf, ANATOMIX_VARIANTS, _load_handling_compile
        from anatomix.model.network import Unet
        wf = os.environ.get('MINDSET_ANATOMIX_WEIGHTS')                # local <variant>.pth instead of the HF download
        if pretrained and wf:
            self.backbone = _load_handling_compile(Unet(**ANATOMIX_VARIANTS[variant]['unet_kwargs']), torch.load(wf, map_location='cpu'))
        else:
            self.backbone = load_from_hf(variant) if pretrained else Unet(**ANATOMIX_VARIANTS[variant]['unet_kwargs'])
        c = {'anatomix-dev': 32, 'anatomix': 16}[variant]
        self.d, self.norm, self.scale, self.variant = d, norm, scale, variant
        self.lora, self.lora_alpha = lora, (lora_alpha or float(lora))
        if lora:                                                       # frozen backbone + conv-LoRA in every conv
            self.backbone.requires_grad_(False)
            for name, m in list(self.backbone.named_modules()):
                for k, ch in list(m.named_children()):
                    if isinstance(ch, nn.Conv3d):
                        setattr(m, k, LoRAConv3d(ch, lora, self.lora_alpha))
        self.head = nn.Conv3d(c, d, 1)

    def _features(self, x):
        n = x.shape[2:]
        x = F.pad(x, [p for m in reversed(n) for p in (0, (-m) % 32)], mode='replicate')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if self.training or x.shape[2] <= 224:
                f = self.backbone(x).float()
            else:                                                      # inference: x tiles with 32-voxel context
                out, tile, ov = [], 160, 32
                for s0 in range(0, x.shape[2], tile):
                    lo, hi = max(s0 - ov, 0), min(s0 + tile + ov, x.shape[2])
                    out.append(self.backbone(x[:, :, lo:hi]).float()[:, :, s0 - lo:s0 - lo + min(tile, x.shape[2] - s0)])
                f = torch.cat(out, 2)
        return F.normalize(f[..., :n[0], :n[1], :n[2]], dim=1)

    def forward(self, x):
        out = self.head(F.avg_pool3d(self._features(x), 2))
        if self.norm == 'voxel':
            return out * (self.scale * out.shape[1] ** 0.5 / out.norm(dim=1, keepdim=True).clamp_min(1e-6))
        return out * (self.scale / out.pow(2).mean().sqrt().clamp_min(1e-8))


class AnatomixRaw(AnatomixFeat):
    """ZERO-SHOT anatomix-dev features (frozen released weights, no head, no training): backbone features L2-normalised
    per voxel, average-pooled by 2 to the feature grid and scaled to the MIND-12 descriptor RMS (as the frozen anatomix
    experiments of the research code)."""

    def __init__(self, scale=TARGET_RMS, variant='anatomix-dev'):
        super().__init__(scale=scale, variant=variant)
        del self.head
        self.requires_grad_(False)

    def forward(self, x):
        out = F.avg_pool3d(self._features(x), 2)
        return out * (self.scale / out.pow(2).mean().sqrt().clamp_min(1e-8))


def _to_grid(f, shape):
    return f if f.shape[2:] == shape else F.interpolate(f, size=shape, mode='trilinear', align_corners=False)


class ConcatDesc(nn.Module):
    """ZERO-TRAINING late fusion of two trained models: per stage, [stage descriptor of `a` (StageDescNet) ; descriptor of
    `b` (AnatomixFeat, one head for all stages)] / sqrt(2). Both parts have the same per-voxel norm, so the GN data term is
    the mean of the two SSDs and the lambdas of `a` keep their meaning. Input: (bank input of a, full-res input of b)."""
    dual = True

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b
        self.S, self.configs, self.n_img, self.scale = a.S, a.configs, a.n_img, a.scale

    def forward(self, x):
        xa, xb = x
        A = self.a(xa).view(1, self.S, -1, *xa.shape[2:])
        B = _to_grid(self.b(xb), xa.shape[2:])[:, None].expand(-1, self.S, -1, -1, -1, -1)
        return torch.cat([A, B], 2).reshape(1, -1, *xa.shape[2:]) / 2 ** 0.5


class FusionDescNet(StageDescNet):
    """EARLY fusion, trained end to end: the stage heads mix [120-ch SSC bank ; 32-ch anatomix-dev backbone features]
    (backbone L2-normalised per voxel, pooled by 2 to the feature grid, frozen + conv-LoRA), with one gate per stage and
    input channel. The FiLM context encoder is unchanged (SSC bank + HU windows). Input: (bank input, full-res input)."""
    dual = True

    def __init__(self, K=120, S=7, d=16, hidden=32, scale=TARGET_RMS, norm='voxel', film=True,
                 enc_widths=(24, 32, 48, 64), lora=16, lora_alpha=None, pretrained=True, variant='anatomix-dev'):
        self.K_bank, self.n_aux = K, {'anatomix-dev': 32, 'anatomix': 16}[variant]
        super().__init__(K + self.n_aux, S, d, hidden, scale, norm, film, enc_widths)
        if film:                                                        # context encoder on the bank only, as StageDescNet
            self.enc = ContextEncoder(K + self.n_img, S * hidden, self.enc_widths)
        self.anx = AnatomixFeat(d, scale, variant=variant, pretrained=pretrained, lora=lora, lora_alpha=lora_alpha)
        del self.anx.head

    def forward(self, x):
        xb, xf = x
        aux = _to_grid(F.avg_pool3d(self.anx._features(xf), 2), xb.shape[2:])
        return self.heads(torch.cat([xb[:, :self.K_bank], aux], 1), xb)
