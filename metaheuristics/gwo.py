"""Grey Wolf Optimizer (GWO).

Vectorised Python port of the reference MATLAB code by S. Mirjalili
(``matlab/GWO``, BSD licence) for S. Mirjalili, S. M. Mirjalili and A. Lewis,
"Grey Wolf Optimizer", Advances in Engineering Software 69 (2014) 46-61.
doi:10.1016/j.advengsoft.2013.12.007

The alpha / beta / delta bookkeeping deliberately keeps the reference
behaviour (a new alpha does not demote the old alpha to beta), so results are
comparable with the MATLAB implementation.
"""

from __future__ import annotations

import numpy as np

from .core import OptimizationResult, as_bounds, evaluate, initialization, make_rng


def gwo(pop: int, max_iter: int, lb, ub, dim: int, fobj, seed=None) -> OptimizationResult:
    rng = make_rng(seed)
    lb, ub = as_bounds(lb, ub, dim)

    alpha_x, beta_x, delta_x = np.zeros(dim), np.zeros(dim), np.zeros(dim)
    alpha_f = beta_f = delta_f = np.inf

    X = initialization(pop, dim, ub, lb, rng)
    curve = np.empty(max_iter)
    nfe_hist = np.empty(max_iter, dtype=np.int64)
    nfe = 0

    for it in range(max_iter):
        X = np.clip(X, lb, ub)
        F = evaluate(fobj, X)
        nfe += pop

        for i in range(pop):
            f = F[i]
            if f < alpha_f:
                alpha_f, alpha_x = f, X[i].copy()
            if alpha_f < f < beta_f:
                beta_f, beta_x = f, X[i].copy()
            if alpha_f < f and beta_f < f < delta_f:
                delta_f, delta_x = f, X[i].copy()

        a = 2.0 - it * (2.0 / max_iter)  # decreases linearly from 2 to 0

        def step(leader):
            A = 2.0 * a * rng.random((pop, dim)) - a
            C = 2.0 * rng.random((pop, dim))
            return leader - A * np.abs(C * leader - X)

        X = (step(alpha_x) + step(beta_x) + step(delta_x)) / 3.0

        curve[it] = alpha_f
        nfe_hist[it] = nfe

    return OptimizationResult(float(alpha_f), alpha_x, curve, nfe_hist)
