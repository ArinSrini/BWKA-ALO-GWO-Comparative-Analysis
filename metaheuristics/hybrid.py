"""BWKA-PSO: the hybrid proposed in Section VIII (Future Work) of the paper.

The paper concludes that BWKA is a strong *global* searcher (high
exploration / exploitation ratio, good at escaping local optima) but slow to
refine, while PSO converges quickly once a promising region is known. It
proposes to "use BWKA for a global search up to a certain threshold of
iterations or once it has found candidate solutions ... [then] switch to PSO
for the exploitation phase", with two possible switch points:

* an **iteration count** (switch after ``switch_frac * max_iter`` iterations), or
* a **convergence threshold** (switch when the best solution has not improved
  for ``patience`` consecutive iterations).

This module implements both triggers - whichever fires first. At the switch
the whole BWKA population (not only the leader) seeds the swarm, so the
diversity built up during exploration is kept, and PSO runs with the
standard constriction-coefficient setting (chi = 0.7298, c1 = c2 = 1.49618).
"""

from __future__ import annotations

import numpy as np

from .bwka import bwka_step
from .core import OptimizationResult, as_bounds, evaluate, initialization, make_rng
from .pso import pso_from_population


def bwka_pso(pop: int, max_iter: int, lb, ub, dim: int, fobj, seed=None,
             switch_frac: float = 0.5, patience: int = 25, rel_tol: float = 1e-6,
             chi: float = 0.7298, c1: float = 1.49618, c2: float = 1.49618
             ) -> OptimizationResult:
    """Run BWKA, then hand the population to PSO.

    Parameters
    ----------
    switch_frac : float
        Hard switch after ``switch_frac * max_iter`` BWKA iterations.
    patience, rel_tol : int, float
        Early switch when the best fitness has not improved by more than a
        relative ``rel_tol`` for ``patience`` consecutive iterations.
    chi, c1, c2 : float
        Constriction-coefficient PSO (Clerc & Kennedy, 2002) used for the
        exploitation phase; ``chi`` acts as a constant inertia weight.
    """
    rng = make_rng(seed)
    lb, ub = as_bounds(lb, ub, dim)

    # Phase 1: BWKA exploration, one iteration at a time so stagnation can be
    # detected. Uses exactly the same update as metaheuristics.bwka.
    X = initialization(pop, dim, ub, lb, rng)
    F = evaluate(fobj, X)
    nfe = pop
    curve = np.empty(max_iter)
    nfe_hist = np.empty(max_iter, dtype=np.int64)

    best_f = float(F.min())
    best_x = X[int(np.argmin(F))].copy()
    stall = 0
    max_bwka = int(round(switch_frac * max_iter))
    t = 0
    switch_reason = "iteration"
    while t < max_bwka:
        X, F = bwka_step(X, F, t + 1, max_iter, lb, ub, fobj, rng)
        nfe += 2 * pop
        b = int(np.argmin(F))
        if F[b] < best_f - rel_tol * abs(best_f):
            stall = 0
        else:
            stall += 1
        if F[b] < best_f:
            best_f, best_x = float(F[b]), X[b].copy()
        curve[t], nfe_hist[t] = best_f, nfe
        t += 1
        if stall >= patience:
            switch_reason = "stagnation"
            break
    switch_iter = t

    # Phase 2: PSO exploitation seeded with the BWKA population
    remaining = max_iter - t
    if remaining > 0:
        gf, gx, pcurve, per_iter = pso_from_population(
            X, F, remaining, lb, ub, fobj, rng, w_start=chi, w_end=chi, c1=c1, c2=c2,
            gbest=(best_x, best_f))
        curve[t:] = np.minimum(pcurve, best_f)
        nfe_hist[t:] = nfe + per_iter * np.arange(1, remaining + 1)
        if gf < best_f:
            best_f, best_x = gf, gx

    return OptimizationResult(best_f, best_x, curve, nfe_hist,
                              {"switch_iter": switch_iter, "switch_reason": switch_reason})


__all__ = ["bwka_pso"]
