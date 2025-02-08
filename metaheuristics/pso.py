"""Particle Swarm Optimization (PSO) with linearly decreasing inertia weight.

J. Kennedy and R. Eberhart, "Particle swarm optimization", Proc. ICNN'95,
pp. 1942-1948; inertia schedule of Shi & Eberhart (1998).

:func:`pso_from_population` lets another algorithm hand over its population,
which is how the BWKA-PSO hybrid (``hybrid.py``) switches to exploitation.
"""

from __future__ import annotations

import numpy as np

from .core import OptimizationResult, as_bounds, evaluate, initialization, make_rng


def pso_from_population(X, F, iters, lb, ub, fobj, rng, w_start=0.9, w_end=0.4, c1=2.0,
                        c2=2.0, vmax_frac=0.2, gbest=None):
    """Run ``iters`` PSO iterations starting from population ``X`` with fitness ``F``.

    Returns ``(best_f, best_x, curve, evals_per_iter)``.
    """
    n, dim = X.shape
    X = X.copy()
    V = np.zeros_like(X)
    vmax = vmax_frac * (ub - lb)
    P, PF = X.copy(), F.copy()
    g = int(np.argmin(PF))
    gx, gf = P[g].copy(), float(PF[g])
    if gbest is not None and gbest[1] < gf:
        gx, gf = gbest[0].copy(), float(gbest[1])

    curve = np.empty(iters)
    for k in range(iters):
        w = w_start - (w_start - w_end) * k / max(iters - 1, 1)
        r1, r2 = rng.random((n, dim)), rng.random((n, dim))
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (gx - X), -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        Fx = evaluate(fobj, X)
        better = Fx < PF
        P[better], PF[better] = X[better], Fx[better]
        g = int(np.argmin(PF))
        if PF[g] < gf:
            gx, gf = P[g].copy(), float(PF[g])
        curve[k] = gf
    return gf, gx, curve, n


def pso(pop: int, max_iter: int, lb, ub, dim: int, fobj, seed=None, **kw) -> OptimizationResult:
    rng = make_rng(seed)
    lb, ub = as_bounds(lb, ub, dim)
    X = initialization(pop, dim, ub, lb, rng)
    F = evaluate(fobj, X)
    gf, gx, curve, per_iter = pso_from_population(X, F, max_iter, lb, ub, fobj, rng, **kw)
    nfe = pop + per_iter * np.arange(1, max_iter + 1)
    return OptimizationResult(gf, gx, curve, nfe)
