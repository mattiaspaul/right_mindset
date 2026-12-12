"""Probabilistic dense displacement (PDD) initialisation: the 3D 'deeds' layer of PDD-Net on the stage-0 descriptors.

At a coarse control grid (every `stride` feature voxels) the descriptor SSD is evaluated for a dense cube of
(2 radius + 1)^3 displacements spaced `step` feature voxels, normalised by its mean (temperature independent of the
descriptor scale); two rounds of approximate min-convolution in label space + mean field over 5^3 control points;
softmax(-temp * cost); soft-argmax, smoothed and trilinearly interpolated to a dense field. Fully differentiable;
every stage is checkpointed, so backward holds only the (points x labels) cost tensors between stages.
Units: feature voxels; moving sampled at p + u(p).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from ..toolbox.grid import sample, base_grid, gaussian_blur


def _ck(fn, *args):
    if torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _chunk_cost(fix, Ms, P, off):
    """SSD of fixed descriptors at the control points P (3, Pn) vs moving at P + off for a chunk of labels off (3, Lc)"""
    mov = sample(Ms, (P[:, :, None] + off[:, None, :])[None])          # (1, C, Pn, Lc)
    return ((fix - mov) ** 2).mean(1)[0]


def minconv(c, w):
    """approximate min-convolution over the (w, w, w) label cube of costs c (P, L)"""
    c = F.pad(c.view(-1, 1, w, w, w), [3] * 6, mode='replicate')
    c = F.avg_pool3d(F.avg_pool3d(-F.max_pool3d(-c, 3, 1), 3, 1), 3, 1)
    return c.view(-1, w ** 3)


def meanfield(c, grid):
    """costs (P, L) averaged over 5^3 neighbouring control points (two 3^3 boxes)"""
    L = c.shape[1]
    v = F.pad(c.t().reshape(1, L, *grid), [2] * 6, mode='replicate')
    return F.avg_pool3d(F.avg_pool3d(v, 3, 1), 3, 1).reshape(L, -1).t()


class PDD(nn.Module):
    def __init__(self, stride=4, radius=6, step=1.5, meanfield_weight=1., temp=300., smooth=2, sigma=None, chunk=256):
        """stride: control-point spacing, radius / step: label cube (feature voxels); costs
        cost0 = D, cost = cost0 + mf * meanfield(minconv(cost0)), probabilities softmax(-temp * meanfield(minconv(cost)));
        smooth: 3^3 box passes over the soft-argmax control-grid field; sigma: Gaussian pre-smoothing (stride / 2)"""
        super().__init__()
        self.stride, self.radius, self.step, self.chunk, self.smooth = stride, radius, step, chunk, smooth
        self.mf, self.temp = meanfield_weight, temp
        self.sigma = stride / 2 if sigma is None else sigma
        w = 2 * radius + 1
        o = (torch.arange(w, dtype=torch.float32) - radius) * step
        self.register_buffer('offsets', torch.stack(torch.meshgrid(o, o, o, indexing='ij'), -1).view(-1, 3))

    def control_points(self, shape, device, dtype):
        """(1, 3, gx, gy, gz) control points, the grid centred in the volume"""
        ax = []
        for n in shape:
            k = torch.arange(0, n, self.stride, device=device, dtype=dtype)
            ax.append(k + (n - 1 - k[-1]) / 2)
        return torch.stack(torch.meshgrid(*ax, indexing='ij'), 0)[None]

    def data_cost(self, Ff, Fm, pts):
        Fs, Ms = _ck(gaussian_blur, Ff, self.sigma), _ck(gaussian_blur, Fm, self.sigma)
        P = pts[0].reshape(3, -1)
        fix = sample(Fs, P[None, :, :, None])                           # (1, C, P, 1)
        D = []
        for s in range(0, len(self.offsets), self.chunk):
            off = self.offsets[s:s + self.chunk].t().to(pts.dtype)
            D.append(_ck(_chunk_cost, fix, Ms, P, off))
        D = torch.cat(D, 1)                                             # (P, L)
        return D / D.mean()

    def soft_costs(self, Ff, Fm, pts):
        """-> label probabilities (P, L) and soft-argmax displacement at the control points (1, 3, gx, gy, gz)"""
        grid = pts.shape[2:]
        w = 2 * self.radius + 1
        cost0 = self.data_cost(Ff, Fm, pts)
        cost = _ck(meanfield, _ck(minconv, cost0, w), grid)
        cost = cost0 + self.mf * cost
        cost = _ck(meanfield, _ck(minconv, cost, w), grid)
        soft = F.softmax(-self.temp * cost, 1)
        pred = (soft @ self.offsets.to(soft.dtype)).t().reshape(1, 3, *grid)
        return soft, pred

    def register(self, Ff, Fm):
        """-> dense displacement u0 (1, 3, X, Y, Z) on the feature grid and (soft, control points) for the
        non-local losses (losses.nonlocal_loss)"""
        shape = Ff.shape[2:]
        pts = self.control_points(shape, Ff.device, Ff.dtype)
        soft, pred = self.soft_costs(Ff, Fm, pts)
        for _ in range(self.smooth):
            pred = F.avg_pool3d(F.pad(pred, [1] * 6, mode='replicate'), 3, 1)
        x0 = pts[0, :, 0, 0, 0].view(1, 3, 1, 1, 1)
        u0 = sample(pred, (base_grid(shape, pred.device, pred.dtype) - x0) / self.stride)
        return u0, (soft, pts)
