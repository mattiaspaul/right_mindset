"""Linear solvers for one Gauss-Newton step on a cubic B-spline grid,

    A dc = b,   A = B^T H B + lam R + mu I,   mu = damping * mean diag(B^T H B),

with H the voxel-wise 3x3 GN Hessian (given as its 6 unique components H6), R the bending energy. Optional spatially
varying regularisation: R is replaced by S R S, S = diag(s), s > 0 one weight per control point (s = None: S = I);
the adjoint then also gives dL/ds = -lam (gb (.) R(s x) + x (.) R(s gb)), summed over the 3 components. Both solvers are
torch.autograd.Functions with adjoint backward passes, so descriptors, lambda and everything upstream receive exact
gradients without differentiating through the factorisation / iterations:

    gb = A^{-1} gx,   dL/dA = -gb x^T,
    dL/dH_ab(x) = -(B gb_a)(x) (B x_b)(x)  (+ the (b, a) term for a != b),   dL/dlam = -sum_a gb_a^T R x_a,

plus the damping path through mu.

* CholeskySolve: dense (3N)^2 system, Cholesky factor (coarse levels).
* CGSolve: matrix-free preconditioned CG with exact 3x3 block-Jacobi preconditioner (fine levels).
* solve_autograd: plain autograd through assembly and Cholesky (memory heavy; reference for tests).
"""
import torch
from .bspline import axes_apply, bending_apply

PAIRS6 = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]             # order of the 6 unique Hessian components
CG_MIN_UNKNOWNS = 30000                                                 # solver 'auto': CG above this many unknowns


def assemble_system(H6blocks, N):
    """(6, N, N) blocks -> full symmetric (3N, 3N) matrix with 3x3 block layout"""
    idx = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 3, (1, 2): 4, (2, 2): 5}
    rows = []
    for a in range(3):
        rows.append(torch.cat([H6blocks[idx[(min(a, b), max(a, b))]] for b in range(3)], 1))
    return torch.cat(rows, 0)


def weighted_bending(spline, s=None):
    """dense S R S (R if s is None); s: (n1, n2, n3) control-point weights"""
    R = spline.bending()
    if s is None:
        return R
    sf = s.reshape(-1)
    return sf[:, None] * R * sf[None, :]


def system_matrix(H6, lam, damping, spline, s=None):
    """A = B^T H B + lam S R S + mu I (block layout) and mu"""
    N = spline.N
    Hb = spline.project_hessian(H6)
    mu = damping * torch.stack([Hb[i].diagonal() for i in (0, 3, 5)]).mean()
    reg = lam * weighted_bending(spline, s) + mu * torch.eye(N, device=Hb.device, dtype=Hb.dtype)   # xx, yy, zz only
    if torch.is_grad_enabled():
        return assemble_system(Hb + reg[None] * Hb.new_tensor([1, 0, 0, 1, 0, 1]).view(6, 1, 1), N), mu
    A = Hb.new_empty(3 * N, 3 * N)                                     # no grad: write the blocks in place
    for p, (a, b) in enumerate(PAIRS6):
        blk = Hb[p] + reg if a == b else Hb[p]
        A[a * N:(a + 1) * N, b * N:(b + 1) * N] = blk
        if a != b:
            A[b * N:(b + 1) * N, a * N:(a + 1) * N] = blk.T
    return A, mu


def solve_autograd(H6, b, lam, damping, spline, s=None):
    """reference: autograd through assembly and Cholesky"""
    A, _ = system_matrix(H6, lam, damping, spline, s)
    return torch.cholesky_solve(b[:, None], torch.linalg.cholesky(A))[:, 0]


def _factor(A):
    """Cholesky factor computed in place (reuses A's storage)"""
    L, _ = torch.linalg.cholesky_ex(A, out=(A, torch.empty((), dtype=torch.int32, device=A.device)))
    return L


def _hessian_grad(sp, damping, x, gb):
    """dL/dH6 from the solution x and the adjoint gb (both flat (3N,) or (3, n1, n2, n3)), incl. the damping path"""
    N = sp.N
    X, G = sp.dense(x.view(3, *sp.n))[0], sp.dense(gb.view(3, *sp.n))[0]
    gH6 = torch.stack([-(G[a] * X[b] + (G[b] * X[a] if a != b else 0)) for a, b in PAIRS6], 0)
    gmu = -(gb * x).sum()                                               # mu = damping/(3N) sum_a sum_x w(x) H_aa(x)
    w = [(a.B ** 2).sum(0) for a in sp.ax]
    wB = torch.einsum('x,y,z->xyz', *w) * (damping / (3 * N))
    for i in (0, 3, 5):
        gH6[i] = gH6[i] + gmu * wB
    return gH6


class CholeskySolve(torch.autograd.Function):
    """x = A(H6, lam)^{-1} b; the backward re-assembles and re-factorises A (recompute) instead of storing the
    (3N)^2 factor between forward and backward"""

    @staticmethod
    def forward(ctx, H6, b, lam, damping, spline, s=None):
        with torch.no_grad():
            L = _factor(system_matrix(H6, lam, damping, spline, s)[0])
            x = torch.cholesky_solve(b[:, None], L)[:, 0]
        ctx.spline, ctx.damping = spline, damping
        ctx.save_for_backward(H6, lam, x, s)
        return x

    @staticmethod
    def backward(ctx, gx):
        sp, N = ctx.spline, ctx.spline.N
        H6, lam, x, s = ctx.saved_tensors
        with torch.no_grad():
            L = _factor(system_matrix(H6, lam, ctx.damping, sp, s)[0])
        gb = torch.cholesky_solve(gx[:, None], L)[:, 0]
        del L
        gH6 = _hessian_grad(sp, ctx.damping, x, gb)
        X, G = x.view(3, N), gb.view(3, N)
        glam = -(G * (X @ weighted_bending(sp, s))).sum()
        gs = None
        if s is not None and ctx.needs_input_grad[5]:
            sf, R = s.reshape(-1), sp.bending()
            gs = (-lam * (G * ((X * sf) @ R) + X * ((G * sf) @ R)).sum(0)).view_as(s)
        return gH6, gb, glam, None, None, gs


class SplineSystem:
    """A c = B^T H B c + lam R c + mu c without forming A (c as (3, n1, n2, n3)). Block-Jacobi preconditioner: the
    exact 3x3 diagonal blocks per control point, sum_x B_n(x)^2 H_ab(x) + (lam R_nn + mu) I, inverted."""

    def __init__(self, H6, lam, damping, spline, s=None):
        self.H6, self.lam, self.sp, self.s = H6, lam, spline, s
        D6 = axes_apply([a.B ** 2 for a in spline.ax], H6)              # diagonals of the 6 blocks of B^T H B
        self.mu = damping * D6[[0, 3, 5]].mean()
        self.R_terms = spline.bending_terms()
        dR = sum(w * torch.einsum('i,j,k->ijk', *(m.diagonal() for m in mats)) for mats, w in self.R_terms)
        M = D6.new_empty(*spline.n, 3, 3)
        for p, (a, b) in enumerate(PAIRS6):
            M[..., a, b] = D6[p]
            M[..., b, a] = D6[p]
        if s is not None:
            dR = dR * s ** 2
        M = M + (lam * dR + self.mu)[..., None, None] * torch.eye(3, device=M.device, dtype=M.dtype)
        self.Minv = torch.linalg.inv(M)

    def R(self, c):
        """S R S c (R c without weights)"""
        if self.s is None:
            return bending_apply(self.R_terms, c)
        return self.s * bending_apply(self.R_terms, self.s * c)

    def __call__(self, c):
        X = self.sp.dense(c)[0]
        H = self.H6
        HX = torch.stack([H[0] * X[0] + H[1] * X[1] + H[2] * X[2],
                          H[1] * X[0] + H[3] * X[1] + H[4] * X[2],
                          H[2] * X[0] + H[4] * X[1] + H[5] * X[2]], 0)
        return self.sp.transpose(HX) + self.lam * self.R(c) + self.mu * c

    def precond(self, r):
        return torch.einsum('ijkab,bijk->aijk', self.Minv, r)

    def solve(self, b, tol=1e-6, max_iter=500):
        """PCG from 0, stops at |r| <= tol |b| -> (x, iterations)"""
        x = torch.zeros_like(b)
        r = b.clone()
        z = self.precond(r)
        p = z.clone()
        rz = (r * z).sum()
        bn = b.norm()
        if bn == 0:
            return x, 0
        for it in range(1, max_iter + 1):
            Ap = self(p)
            alpha = rz / (p * Ap).sum()
            x = x + alpha * p
            r = r - alpha * Ap
            if r.norm() <= tol * bn:
                break
            z = self.precond(r)
            rz_new = (r * z).sum()
            if rz_new == 0:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
        return x, it


class CGSolve(torch.autograd.Function):
    """CholeskySolve with matrix-free PCG for the forward and the adjoint solve; memory O(N + voxels)"""

    @staticmethod
    def forward(ctx, H6, b, lam, damping, spline, tol=1e-5, s=None):
        with torch.no_grad():
            x, _ = SplineSystem(H6, lam, damping, spline, s).solve(b.view(3, *spline.n), tol)
        ctx.spline, ctx.damping, ctx.tol = spline, damping, tol
        ctx.save_for_backward(H6, lam, x, s)
        return x.reshape(-1)

    @staticmethod
    def backward(ctx, gx):
        sp = ctx.spline
        H6, lam, x, s = ctx.saved_tensors
        with torch.no_grad():
            S = SplineSystem(H6, lam, ctx.damping, sp, s)
            gb, _ = S.solve(gx.view(3, *sp.n), ctx.tol)
            gH6 = _hessian_grad(sp, ctx.damping, x, gb)
            glam = -(gb * S.R(x)).sum()
            gs = None
            if s is not None and ctx.needs_input_grad[6]:
                gs = -lam * (gb * bending_apply(S.R_terms, s * x) + x * bending_apply(S.R_terms, s * gb)).sum(0)
        return gH6, gb.reshape(-1), glam, None, None, None, gs
