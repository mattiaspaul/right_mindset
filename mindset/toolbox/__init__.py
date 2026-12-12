"""Numerical toolbox: dense-grid sampling / warping, cubic B-splines, Gauss-Newton linear solvers with adjoints."""
from .grid import (base_grid, sample, warp, sample_points, inside_mask, central_diff, jacobian_det, gaussian_blur,
                   feat_to_fullres)
from .bspline import BSpline3D, splines_to_fullres
from .solvers import CholeskySolve, CGSolve, solve_autograd, CG_MIN_UNKNOWNS, PAIRS6
