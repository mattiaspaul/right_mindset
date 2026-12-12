"""MIND-SSC self-similarity descriptors and the 120-channel SSC bank.

MIND-SSC (Heinrich et al. 2013): for the 12 pairs of the 6-neighbourhood at distance sqrt(2) (scaled by the dilation),
the box-filtered (patch radius) squared intensity difference, normalised per voxel by exp(-(D - min D) / mean(D - min D)).
The bank stacks 10 configurations, dilation {1, 2, 3, 4, 6} x patch radius {1, 2} = 120 channels; MIND-12 is the
(dilation 2, radius 1) block. Descriptors are computed at full resolution and average-pooled to the feature grid.
"""
import itertools
import torch
import torch.nn.functional as F


def _ssc12_layout():
    """6-neighbourhood offsets (faces) and the 12 pairs at squared distance 2"""
    offs = torch.tensor([o for o in itertools.product((-1, 0, 1), repeat=3) if 0 < sum(map(abs, o)) <= 1])
    offs = offs[(offs.abs().sum(1) * 10 - offs.argmax(1)).argsort(stable=True)]
    pairs = [(a, b) for a in range(len(offs)) for b in range(a + 1, len(offs))
             if int(((offs[a] - offs[b]) ** 2).sum()) <= 2]
    return offs, pairs


OFFSETS, PAIRS = _ssc12_layout()
BANK = [(d, p) for d in (1, 2, 3, 4, 6) for p in (1, 2)]               # (dilation, patch radius): 10 x 12 = 120 ch
MIND12 = (2, 1)                                                         # classic MIND-SSC configuration


def shift(vol, off):
    """out[p] = vol[p + off], replicate border"""
    off = [int(o) for o in off]
    m = max(abs(o) for o in off)
    if m == 0:
        return vol
    v = F.pad(vol, [m] * 6, mode='replicate')
    X, Y, Z = vol.shape[2:]
    return v[:, :, m + off[0]:m + off[0] + X, m + off[1]:m + off[1] + Y, m + off[2]:m + off[2] + Z]


def box(vol, r):
    """box filter of radius r (replicate border)"""
    if r == 0:
        return vol
    return F.avg_pool3d(F.pad(vol, [r] * 6, mode='replicate'), 2 * r + 1, stride=1)


def mind_normalise(D):
    """in place: exp(-(D - min_c D) / mean_c(D - min_c D)), the variance estimate clamped around its mean"""
    D.sub_(D.min(1, keepdim=True)[0])
    V = D.mean(1, keepdim=True)
    m = V.mean()
    V = V.clamp(0.001 * m, 1000 * m)
    return D.div_(V).neg_().exp_()


def ssc(img, dilation, patch_radius):
    """MIND-SSC (1, 12, X, Y, Z) of img (1, 1, X, Y, Z) at full resolution"""
    sh = [shift(img, o * dilation) for o in OFFSETS]
    D = torch.empty(1, len(PAIRS), *img.shape[2:], device=img.device, dtype=img.dtype)
    for k, (a, b) in enumerate(PAIRS):
        D[:, k:k + 1] = box(((sh[a] - sh[b]) ** 2).sum(1, keepdim=True), patch_radius)
    return mind_normalise(D)


@torch.no_grad()
def ssc_bank(img, configs=BANK, pool=2):
    """SSC per configuration, average-pooled to the feature grid -> (1, 12 * len(configs), X/pool, Y/pool, Z/pool).
    img: intensities in HU / 1000"""
    out_shape = [s // pool for s in img.shape[2:]]
    out = []
    for d, p in configs:
        D = ssc(img, d, p)
        if pool > 1:
            D = F.avg_pool3d(D, pool)
        if list(D.shape[2:]) != out_shape:
            D = F.interpolate(D, size=out_shape, mode='trilinear', align_corners=False)
        out.append(D)
    return torch.cat(out, 1)


def mind12(img, pool=2):
    """plain MIND-SSC (dilation 2, radius 1) on the feature grid"""
    return ssc_bank(img, [MIND12], pool)
