"""Unit tests of the Gauss-Newton toolbox on a small random problem (CPU, float64):
  * Cholesky and matrix-free PCG solutions agree;
  * adjoint gradients (w.r.t. the voxel Hessian H6, the right-hand side b and lambda) of both solvers equal plain
    autograd through assembly + Cholesky;
  * one full GN level is differentiable w.r.t. the descriptors (gradcheck through data terms + adjoint solve).
usage: python tests/test_solvers.py   (GPU if available, float64)"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_default_dtype(torch.float64)
from mindset.toolbox import BSpline3D, CholeskySolve, CGSolve, solve_autograd
from mindset.registration.gauss_newton import gn_level

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
shape, damping = (14, 12, 10), 1e-2
sp = BSpline3D(shape, 4., dev)
J = torch.randn(3, 4, *shape, device=dev)                                           # random Jacobian -> PSD voxel Hessian
pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
H6 = torch.stack([(J[a] * J[b]).sum(0) for a, b in pairs]).requires_grad_()
b = torch.randn(3 * sp.N, device=dev, requires_grad=True)
lam = torch.tensor(0.7, device=dev, requires_grad=True)
w = torch.randn(3 * sp.N, device=dev)                                               # random linear functional of the solution


def grads(fn):
    x = fn()
    g = torch.autograd.grad((x * w).sum(), (H6, b, lam))
    return x.detach(), g


ref_x, ref_g = grads(lambda: solve_autograd(H6, b, lam, damping, sp))
ok = True
for name, fn in (('Cholesky adjoint', lambda: CholeskySolve.apply(H6, b, lam, damping, sp)),
                 ('PCG adjoint', lambda: CGSolve.apply(H6, b, lam, damping, sp, 1e-12))):
    x, g = grads(fn)
    ex = float((x - ref_x).abs().max() / ref_x.abs().max())
    eg = [float((a - r).abs().max() / r.abs().max()) for a, r in zip(g, ref_g)]
    good = ex < 1e-8 and max(eg) < 1e-6
    ok &= good
    print(f"{'OK  ' if good else 'FAIL'} {name}: solution rel. error {ex:.1e}, gradient rel. errors H6 {eg[0]:.1e} "
          f"b {eg[1]:.1e} lambda {eg[2]:.1e}", flush=True)

# end-to-end: gradcheck of one GN level w.r.t. the fixed descriptors (small grid)
shape = (6, 5, 5)
sp = BSpline3D(shape, 2.5, dev)
Ff = torch.randn(1, 1, *shape, device=dev, requires_grad=True)
Fm = torch.randn(1, 1, *shape, device=dev)
u0 = torch.zeros(1, 3, *shape, device=dev)
for solver in ('chol', 'cg'):
    f = lambda F_: gn_level(F_, Fm, u0, sp, steps=2, lam=0.5, damping=1e-2, solver=solver, cg_tol=1e-12).sum()
    # PCG: finite differences see its stopping tolerance (|J| ~ 10, deviations ~ 1e-4); the adjoint itself agrees
    # with autograd to 1e-13 above
    good = torch.autograd.gradcheck(f, (Ff,), eps=1e-6, atol=1e-5 if solver == 'chol' else 1e-3, rtol=1e-4)
    ok &= good
    print(f"{'OK  ' if good else 'FAIL'} gradcheck GN level ({solver}) w.r.t. descriptors", flush=True)
print('ALL OK' if ok else 'FAILURES')
