"""Separable cubic B-splines on a regular control grid: basis matrices per axis, dense evaluation, transpose, the
projection B^T H B of a voxel-wise 3x3 Hessian field, and the bending energy (as a dense matrix for the Cholesky
solver, or as a sum of Kronecker terms for the matrix-free solver)."""
import math
import torch


def _b3(s):
    """cubic B-spline kernel and its first / second derivative at s (in node units)"""
    a = s.abs()
    v0 = 2 / 3 - a ** 2 + 0.5 * a ** 3
    v1 = (2 - a) ** 3 / 6
    d0 = -2 * s + 1.5 * s * a
    d1 = -torch.sign(s) * (2 - a) ** 2 / 2
    h0 = -2 + 3 * a
    h1 = 2 - a
    m0, m1 = a < 1, (a >= 1) & (a < 2)
    z = torch.zeros_like(s)
    B = torch.where(m0, v0, torch.where(m1, v1, z))
    dB = torch.where(m0, d0, torch.where(m1, d1, z))
    ddB = torch.where(m0, h0, torch.where(m1, h1, z))
    return B, dB, ddB


class BSpline1D:
    """nodes t_k = (k - 1) * spacing, k = 0 .. n-1, covering voxels [0, n_vox - 1]"""

    def __init__(self, n_vox, spacing, device='cpu'):
        self.spacing = float(spacing)
        self.n = int(math.ceil((n_vox - 1) / spacing)) + 3
        dt = torch.get_default_dtype()
        self.t = (torch.arange(self.n, device=device, dtype=dt) - 1) * spacing
        x = torch.arange(n_vox, device=device, dtype=dt)
        self.B, self.dB, self.ddB = self.basis(x)                       # (n, n_vox)
        self.G0 = self.B @ self.B.T                                     # Gram matrices for the bending energy
        self.G1 = self.dB @ self.dB.T
        self.G2 = self.ddB @ self.ddB.T

    def basis(self, x):
        s = (x[None, :] - self.t[:, None]) / self.spacing
        B, dB, ddB = _b3(s)
        return B, dB / self.spacing, ddB / self.spacing ** 2


class BSpline3D:
    """coefficients c: (3, n1, n2, n3); dense field: (1, 3, X, Y, Z)"""

    def __init__(self, shape, spacing, device='cpu'):
        self.shape = tuple(shape)
        self.ax = [BSpline1D(s, spacing, device) for s in shape]
        self.n = tuple(a.n for a in self.ax)
        self.N = self.n[0] * self.n[1] * self.n[2]
        self._R = None

    def dense(self, c, B=None):
        Bx, By, Bz = B if B is not None else (a.B for a in self.ax)
        t = torch.einsum('aijk,kz->aijz', c, Bz)
        t = torch.einsum('aijz,jy->aiyz', t, By)
        return torch.einsum('aiyz,ix->axyz', t, Bx)[None]

    def transpose(self, g):
        """B^T applied to a dense (3, X, Y, Z) field -> (3, n1, n2, n3)"""
        Bx, By, Bz = (a.B for a in self.ax)
        t = torch.einsum('axyz,kz->axyk', g, Bz)
        t = torch.einsum('axyk,jy->axjk', t, By)
        return torch.einsum('axjk,ix->aijk', t, Bx)

    def project_hessian(self, H6):
        """H6 (6, X, Y, Z): unique components xx, xy, xz, yy, yz, zz of the voxel-wise 3x3 GN Hessian
        -> (6, N, N) blocks of B^T H B, via separable contractions"""
        (n1, n2, n3) = self.n
        BBx, BBy, BBz = (torch.einsum('ix,jx->ijx', a.B, a.B) for a in self.ax)
        P, X, Y, Z = H6.shape
        t = (H6.reshape(-1, Z) @ BBz.reshape(n3 * n3, Z).T).view(P, X, Y, n3 * n3)
        t = torch.einsum('pxyq,jmy->pxjmq', t, BBy)                     # (P, X, n2, n2, n3^2)
        t = (BBx.reshape(n1 * n1, X) @ t.permute(1, 0, 2, 3, 4).reshape(X, -1))
        t = t.view(n1, n1, P, n2, n2, n3, n3)                           # i, i', p, j, j', k, k'
        return t.permute(2, 0, 3, 5, 1, 4, 6).reshape(P, self.N, self.N)

    def bending_terms(self):
        """bending energy R = sum_t w_t kron(G_t0, G_t1, G_t2) as [((G0, G1, G2), w), ...]"""
        g = [[getattr(a, f'G{o}') for a in self.ax] for o in range(3)]
        return [((g[2][0], g[0][1], g[0][2]), 1.), ((g[0][0], g[2][1], g[0][2]), 1.), ((g[0][0], g[0][1], g[2][2]), 1.),
                ((g[1][0], g[1][1], g[0][2]), 2.), ((g[1][0], g[0][1], g[1][2]), 2.), ((g[0][0], g[1][1], g[1][2]), 2.)]

    def bending(self):
        """dense (N, N) bending-energy matrix (same terms as bending_terms)"""
        if self._R is None:
            k3 = lambda a, b, c: torch.kron(torch.kron(a, b), c)
            g0, g1, g2 = [[getattr(a, f'G{o}') for a in self.ax] for o in range(3)]
            self._R = (k3(g2[0], g0[1], g0[2]) + k3(g0[0], g2[1], g0[2]) + k3(g0[0], g0[1], g2[2])
                       + 2 * (k3(g1[0], g1[1], g0[2]) + k3(g1[0], g0[1], g1[2]) + k3(g0[0], g1[1], g1[2])))
        return self._R


def axes_apply(mats, c):
    """c (..., p, q, r) -> (..., i, j, k) with mats[0] (i, p), mats[1] (j, q), mats[2] (k, r), one axis at a time"""
    c = torch.einsum('kr,...pqr->...pqk', mats[2], c)
    c = torch.einsum('jq,...pqk->...pjk', mats[1], c)
    return torch.einsum('ip,...pjk->...ijk', mats[0], c)


def bending_apply(terms, c):
    """R c for coefficients c (..., n1, n2, n3) without forming R"""
    return sum(w * axes_apply(mats, c) for mats, w in terms)


def splines_to_fullres(levels, full_shape, pool=2):
    """multi-level spline field [(BSpline3D, c), ...] on the feature grid evaluated exactly on the full-res grid,
    in full-res voxel units"""
    u = 0
    for sp, c in levels:
        B = []
        for d, a in enumerate(sp.ax):
            x = (torch.arange(full_shape[d], dtype=c.dtype, device=c.device) - (pool - 1) / 2) / pool
            B.append(a.basis(x)[0])
        u = u + sp.dense(c, B)
    return u * pool
