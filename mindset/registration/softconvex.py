"""Ablation (differentiable ConvexAdam): coupled-convex initialisation (the convex step of ConvexAdam, Siebert et al. 2021), as an alternative
to pdd.PDD with the same register() interface: SSD cost volume of the (stage-0) descriptors average-pooled to a coarse
grid (grid_sp feature voxels) over an integer label cube (2 * disp_hw + 1)^3 in pooled-grid units, smoothed by two 3^3
box filters and normalised by its mean; then the coupled convex iterations (coupling weights 0.003 ... 1 to the
3^3-smoothed current field) with every argmin replaced by a softmin softmax(-temp * cost), so the estimated
transformation is differentiable w.r.t. the descriptors. temp -> inf recovers the hard (ConvexAdam) solution, which
hard=True computes exactly (argmin, no gradient). Box smoothing uses replicate padding (ConvexAdam: zero padding).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from ..toolbox.grid import sample, base_grid

COEFFS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.)


def _box(x):
    return F.avg_pool3d(F.pad(x, [1] * 6, mode='replicate'), 3, 1)


def _ssd_chunk(Pf, Mp, off, h):
    """SSD of fixed vs shifted padded moving for a chunk of integer offsets -> (Lc, gx, gy, gz)"""
    g = Pf.shape[2:]
    out = []
    for o in off.tolist():
        m = Mp[:, :, h + o[0]:h + o[0] + g[0], h + o[1]:h + o[1] + g[1], h + o[2]:h + o[2] + g[2]]
        out.append((Pf - m).pow(2).sum(1))
    return torch.cat(out)


class SoftConvex(nn.Module):
    def __init__(self, grid_sp=3, disp_hw=4, temp=100., coeff_scale=1., hard=False, chunk=81):
        super().__init__()
        self.g, self.h, self.temp, self.cs, self.hard, self.chunk = grid_sp, disp_hw, temp, coeff_scale, hard, chunk
        r = torch.arange(-disp_hw, disp_hw + 1)
        self.register_buffer('cube', torch.stack(torch.meshgrid(r, r, r, indexing='ij'), -1).view(-1, 3))
        self.register_buffer('offsets', self.cube.float() * grid_sp)  # labels in feature voxels (nonlocal_loss)

    def control_points(self, shape, device, dtype):
        """centres of the pooled cells (feature voxel coordinates) (1,3,gx,gy,gz)"""
        ax = [torch.arange(n // self.g, device=device, dtype=dtype) * self.g + (self.g - 1) / 2 for n in shape]
        return torch.stack(torch.meshgrid(*ax, indexing='ij'), 0)[None]

    def cost(self, Ff, Fm):
        Pf, Pm = F.avg_pool3d(Ff, self.g), F.avg_pool3d(Fm, self.g)
        Mp = F.pad(Pm, [self.h] * 6, mode='replicate')
        D = []
        for s in range(0, len(self.cube), self.chunk):
            off = self.cube[s:s + self.chunk]
            D.append(torch.utils.checkpoint.checkpoint(_ssd_chunk, Pf, Mp, off, self.h, use_reentrant=False)
                     if torch.is_grad_enabled() else _ssd_chunk(Pf, Mp, off, self.h))
        D = _box(_box(torch.cat(D)[:, None]))[:, 0]                    # (L, gx, gy, gz)
        return D / D.mean()

    def _assign(self, C):
        """(L, N) cost -> (soft (L, N) or None, displacement (3, N) in pooled units)"""
        if self.hard:
            return None, self.cube.t().to(C.dtype)[:, C.argmin(0)]
        p = F.softmax(-self.temp * C, 0)
        return p, self.cube.t().to(C.dtype) @ p

    def solve(self, D):
        grid = D.shape[1:]
        C = D.reshape(D.shape[0], -1)
        sm = lambda d: _box(d.view(1, 3, *grid)).view(3, -1)
        p, d = self._assign(C)
        d = sm(d)
        q = self.cube.t().to(C.dtype)[:, :, None]                     # (3, L, 1)
        for c in COEFFS:
            coupled = C + c * self.cs * (q - d[:, None]).pow(2).sum(0)
            p, d = self._assign(coupled)
            d = sm(d)
        return p, d.view(1, 3, *grid)

    def register(self, Ff, Fm):
        """-> dense displacement u0 (1,3,X,Y,Z) on the feature grid (feature voxels) and (soft (P,L), control points)
        for the non-local losses (None with hard=True); same interface as pdd.PDD.register"""
        shape = Ff.shape[2:]
        pts = self.control_points(shape, Ff.device, Ff.dtype)
        p, d = self.solve(self.cost(Ff, Fm))
        u = sample(d * self.g, (base_grid(shape, d.device, d.dtype) - pts[0, :, 0, 0, 0].view(1, 3, 1, 1, 1)) / self.g)
        return u, (None if p is None else (p.t(), pts))
