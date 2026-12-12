"""Dense-grid helpers shared by all modules.

Conventions (used throughout the package):
* volumes are (1, C, X, Y, Z) tensors, X, Y, Z in numpy / NIfTI index order;
* a displacement u is (1, 3, X, Y, Z) in voxel units of the grid it lives on, channel order (x, y, z);
  fixed voxel p corresponds to moving voxel p + u(p) (the moving image is sampled at p + u(p));
* the feature grid is the full-resolution grid average-pooled by 2: feature index i <-> full-res coordinate 2 i + 0.5.
"""
import math
from collections import OrderedDict
import torch
import torch.nn.functional as F

_grid_cache = OrderedDict()
_GRID_CACHE_MAX = 8     # LRU: training with random crops sees a new shape per sample; an unbounded cache leaked GBs


def base_grid(shape, device, dtype=torch.float32):
    """(1, 3, X, Y, Z) voxel coordinates (LRU-cached, last _GRID_CACHE_MAX shapes)"""
    key = (tuple(shape), str(device), dtype)
    if key in _grid_cache:
        _grid_cache.move_to_end(key)
    else:
        ax = [torch.arange(s, device=device, dtype=dtype) for s in shape]
        _grid_cache[key] = torch.stack(torch.meshgrid(*ax, indexing='ij'), 0)[None]
        while len(_grid_cache) > _GRID_CACHE_MAX:
            _grid_cache.popitem(last=False)
    return _grid_cache[key]


def sample(vol, pts, mode='bilinear', padding='border'):
    """vol (1, C, X, Y, Z) sampled at pts (1, 3, ...) given in absolute voxel coordinates of vol -> (1, C, ...)"""
    X, Y, Z = vol.shape[2:]
    sp = pts.shape[2:]
    p = pts.reshape(1, 3, -1)
    g = torch.stack((p[:, 2] * (2 / (Z - 1)) - 1,
                     p[:, 1] * (2 / (Y - 1)) - 1,
                     p[:, 0] * (2 / (X - 1)) - 1), -1).view(1, -1, 1, 1, 3)
    out = F.grid_sample(vol, g, mode=mode, padding_mode=padding, align_corners=True)
    return out.view(1, vol.shape[1], *sp)


def warp(vol, u, mode='bilinear', padding='border'):
    """vol sampled at p + u(p); u lives on the same grid as vol"""
    return sample(vol, base_grid(u.shape[2:], u.device, u.dtype) + u, mode, padding)


def sample_points(u, pts):
    """dense field u (1, 3, X, Y, Z) at points pts (N, 3) (voxel coordinates of u's grid) -> (N, 3)"""
    return sample(u, pts.t().reshape(1, 3, -1)).view(3, -1).t()


def inside_mask(u, shape):
    """1 where p + u(p) lies inside a volume of the given shape"""
    p = base_grid(u.shape[2:], u.device, u.dtype) + u
    lim = torch.tensor(shape, device=u.device, dtype=u.dtype).view(1, 3, 1, 1, 1) - 1
    return ((p >= 0) & (p <= lim)).all(1, keepdim=True).to(u.dtype)


def central_diff(vol):
    """(1, C, X, Y, Z) -> (3, C, X, Y, Z) central differences, one-sided at the borders"""
    out = []
    for d in (2, 3, 4):
        n = vol.shape[d]
        fwd = torch.cat((vol.narrow(d, 1, n - 1), vol.narrow(d, n - 1, 1)), d)
        bwd = torch.cat((vol.narrow(d, 0, 1), vol.narrow(d, 0, n - 1)), d)
        out.append(0.5 * (fwd - bwd)[0])
    return torch.stack(out, 0)


def jacobian_det(u):
    """u (1, 3, X, Y, Z) in voxel units -> det(I + grad u) on the interior (2-voxel border removed)"""
    g = central_diff(u)                                                # g[d, a] = du_a / dx_d
    J = g.permute(1, 0, 2, 3, 4) + torch.eye(3, device=u.device, dtype=u.dtype).view(3, 3, 1, 1, 1)
    J = J[:, :, 2:-2, 2:-2, 2:-2]
    return (J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
            - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
            + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]))


def gaussian_blur(vol, sigma):
    """separable Gaussian (sigma in voxels, replicate border) of a (1, C, X, Y, Z) volume"""
    if sigma <= 0:
        return vol
    r = int(math.ceil(2.5 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=vol.device, dtype=vol.dtype) / sigma) ** 2)
    k = k / k.sum()
    C = vol.shape[1]
    for d in range(3):
        shp = [1, 1, 1]
        shp[d] = 2 * r + 1
        pad = [0] * 6
        pad[2 * (2 - d)] = pad[2 * (2 - d) + 1] = r
        vol = F.conv3d(F.pad(vol, pad, mode='replicate'), k.view(1, 1, *shp).expand(C, 1, *shp), groups=C)
    return vol


def feat_to_fullres(u, full_shape, pool=2):
    """dense feature-grid field (feature voxel units) -> full-res grid, full-res voxel units"""
    x = (base_grid(full_shape, u.device, u.dtype) - (pool - 1) / 2) / pool
    return sample(u, x) * pool
