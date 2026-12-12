"""Closed-form Gauss-Newton (Levenberg-Marquardt) registration on a pyramid of cubic B-spline grids.

Per level and step: the SSD of the descriptors at the current field gives a voxel-wise 3x3 Hessian H = J^T J and
gradient g = J^T r, with J the symmetric (ESM) descriptor Jacobian (mean of fixed and warped-moving gradients);
projected onto the spline coefficients, B^T H B + lam R + mu I is solved for the coefficient update
(toolbox.solvers: dense Cholesky or matrix-free PCG, both with adjoint backward). Everything is differentiable, so
descriptors and the per-level lambdas are trained through the whole optimisation. Units: feature voxels.
"""
import torch
import torch.utils.checkpoint
from ..toolbox.grid import warp, inside_mask, central_diff, gaussian_blur
from ..toolbox.bspline import BSpline3D, bending_apply
from ..toolbox.solvers import CholeskySolve, CGSolve, solve_autograd, CG_MIN_UNKNOWNS, PAIRS6


def data_terms(Ff, Fm, u, mask_f=None, mask_m=None):
    """voxel-wise H6 (6, X, Y, Z), g (3, X, Y, Z) and the SSD at u; optional masks (1, 1, X, Y, Z) restrict the data
    term (the moving mask is sampled through the warp)"""
    gF = central_diff(Ff)
    Mw = warp(Fm, u)
    w = inside_mask(u, Fm.shape[2:])
    if mask_f is not None:
        w = w * mask_f
    if mask_m is not None:
        w = w * warp(mask_m, u)
    r = (Mw - Ff) * w
    eye = torch.eye(3, device=u.device, dtype=u.dtype).view(3, 1, 3, 1, 1, 1)
    gM = torch.stack([0.5 * (warp(Fm, u + e) - warp(Fm, u - e))[0] for e in eye], 0)   # (grad M) o phi
    J = 0.5 * (gM + gF) * w                                             # (3, C, X, Y, Z)
    H6 = torch.stack([(J[a] * J[b]).sum(0) for a, b in PAIRS6], 0)
    g = (J * r).sum(1)
    return H6, g, (r ** 2).sum()


def control_weights(spline, logw):
    """log-weight map (1, 1, X, Y, Z) on the feature grid -> control-point weights s = exp(logw_cp / 2) (n1, n2, n3),
    logw_cp the B-spline-weighted average of logw around each control point (so S R S weights the bending energy by
    w = exp(logw_cp), and s = 1 for logw = 0)"""
    h = logw[0].expand(3, *logw.shape[2:])
    num = spline.transpose(h)[0]
    den = spline.transpose(torch.ones_like(h))[0].clamp_min(1e-6)
    return torch.exp(0.5 * num / den)


def gn_level(Ff, Fm, u_prev, spline, steps=2, lam=1.0, damping=1e-2, solver='chol', cg_tol=1e-5, mask_f=None,
             mask_m=None, adjoint=True, s=None):
    """GN steps on one spline level -> coefficients c (3, n1, n2, n3) of the increment on top of u_prev.
    solver: 'chol', 'cg' or 'auto' (CG above CG_MIN_UNKNOWNS). The per-step data terms are recomputed in backward
    (checkpoint) instead of storing their graph. adjoint=False: plain autograd (reference).
    s: optional control-point weights (n1, n2, n3) of a spatially varying bending energy S R S."""
    N = spline.N
    use_cg = solver == 'cg' or (solver == 'auto' and 3 * N > CG_MIN_UNKNOWNS)
    R = None if use_cg else spline.bending()
    c = torch.zeros(3, *spline.n, device=Ff.device, dtype=Ff.dtype)
    for _ in range(steps):
        u = u_prev + spline.dense(c)
        if torch.is_grad_enabled():
            H6, g, _ = torch.utils.checkpoint.checkpoint(data_terms, Ff, Fm, u, mask_f, mask_m, use_reentrant=False)
        else:
            H6, g, _ = data_terms(Ff, Fm, u, mask_f, mask_m)
        lam_t = torch.as_tensor(lam, dtype=g.dtype, device=g.device)
        if s is None:
            Rc = bending_apply(spline.bending_terms(), c).reshape(-1) if use_cg else (c.reshape(3, N) @ R).reshape(-1)
        elif use_cg:
            Rc = (s * bending_apply(spline.bending_terms(), s * c)).reshape(-1)
        else:
            sf = s.reshape(-1)
            Rc = (((c.reshape(3, N) * sf) @ R) * sf).reshape(-1)
        b = -(spline.transpose(g).reshape(-1) + lam * Rc)
        if use_cg:
            dc = CGSolve.apply(H6, b, lam_t, damping, spline, cg_tol, s)
        elif adjoint:
            dc = CholeskySolve.apply(H6, b, lam_t, damping, spline, s)
        else:
            dc = solve_autograd(H6, b, lam, damping, spline, s)
        c = c + dc.view_as(c)
    return c


def gn_register(Ff, Fm, levels, u0=None, mask_f=None, mask_m=None, reg_logw=None):
    """levels: list of dicts {spacing, steps, lam, sigma, damping, solver} (spacing and the optional Gaussian
    feature smoothing sigma in feature voxels). Ff, Fm: one descriptor pair or lists with one pair per level.
    u0: initial dense field (e.g. PDD); the levels add increments. reg_logw: optional log-weight map (1, 1, ...) of a
    spatially varying regularisation (control_weights per level). -> [(spline, coefficients)], dense field incl. u0"""
    per_level = isinstance(Ff, (list, tuple))
    Ffs, Fms = (Ff, Fm) if per_level else ([Ff] * len(levels), [Fm] * len(levels))
    shape = Ffs[0].shape[2:]
    u = torch.zeros(1, 3, *shape, device=Ffs[0].device, dtype=Ffs[0].dtype) if u0 is None else u0
    out = []
    for lv, Ff, Fm in zip(levels, Ffs, Fms):
        sp = BSpline3D(shape, lv['spacing'], Ff.device)
        s = lv.get('sigma', 0)
        if s > 0 and torch.is_grad_enabled():
            Fs, Ms = (torch.utils.checkpoint.checkpoint(gaussian_blur, v, s, use_reentrant=False) for v in (Ff, Fm))
        else:
            Fs, Ms = gaussian_blur(Ff, s), gaussian_blur(Fm, s)
        sw = control_weights(sp, reg_logw) if reg_logw is not None else None
        c = gn_level(Fs, Ms, u, sp, lv.get('steps', 2), lv.get('lam', 1.0), lv.get('damping', 1e-2),
                     lv.get('solver', 'auto'), lv.get('cg_tol', 1e-5), mask_f, mask_m, lv.get('adjoint', True), sw)
        u = u + sp.dense(c)
        out.append((sp, c))
    return out, u
