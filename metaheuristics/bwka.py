"""Black-winged Kite Algorithm (BWKA / BKA).

Python port of the reference MATLAB implementation released with
J. Wang, W. Wang, X. Hu et al., "Black-winged kite algorithm: a nature-inspired
meta-heuristic for solving benchmark functions and engineering problems",
Artificial Intelligence Review 57, 98 (2024). doi:10.1007/s10462-024-10723-4
(original code: ``matlab/BKA``, BSD licence).

Two phases per kite and iteration, each followed by greedy selection:

* **Attacking (hovering / diving)** - Eq. (5) of Wang et al.::

      n = 0.05 * exp(-2 (t/T)^2)
      y' = y + n (1 + sin r) y            if p < r
      y' = y + n (2 rand - 1) y           otherwise

* **Migration (leader following)** - Eq. (6)-(8)::

      m  = 2 sin(r + pi/2)
      y' = y + C (y - L)                  if F_i < F_ri
      y' = y + C (L - m y)                otherwise

  where ``L`` is the current leader and ``C`` is a Cauchy(0, 1) random vector.

Implementation notes
--------------------
* ``cauchy="scalar"`` (default) reproduces the official MATLAB code, which
  indexes ``cauchy_value(:, dim)`` and therefore scales the whole migration
  step by **one** Cauchy number. ``cauchy="vector"`` draws an independent
  Cauchy number per dimension, as Eq. (7) of the BKA paper is usually read.
  The choice matters enormously - see ``experiments/run_ablation.py`` and the
  README: the scalar step contracts kites along the line through the leader
  and the origin, which is very effective when the optimum is at the origin
  and much less so when it is not.
* ``r`` is drawn per kite and per iteration (the MATLAB file draws it once per
  run; this has a negligible effect on results).
* The best-so-far solution is tracked explicitly (the MATLAB ``if
  (XFit<XLeader_Fit)`` compares a vector with a scalar), and the migration
  partner is drawn from ``1..pop`` (MATLAB hard-codes 30).
"""

from __future__ import annotations

import numpy as np

from .core import OptimizationResult, as_bounds, evaluate, initialization, make_rng


def bwka(pop: int, max_iter: int, lb, ub, dim: int, fobj, seed=None, p: float = 0.9,
         cauchy: str = "scalar", return_population: bool = False) -> OptimizationResult:
    if cauchy not in ("scalar", "vector"):
        raise ValueError("cauchy must be 'scalar' or 'vector'")
    rng = make_rng(seed)
    lb, ub = as_bounds(lb, ub, dim)

    X = initialization(pop, dim, ub, lb, rng)
    F = evaluate(fobj, X)
    nfe = pop

    b = int(np.argmin(F))
    best_x, best_f = X[b].copy(), float(F[b])

    curve = np.empty(max_iter)
    nfe_hist = np.empty(max_iter, dtype=np.int64)

    for t in range(1, max_iter + 1):
        X, F = bwka_step(X, F, t, max_iter, lb, ub, fobj, rng, p, cauchy)
        nfe += 2 * pop

        b = int(np.argmin(F))
        if F[b] < best_f:
            best_f, best_x = float(F[b]), X[b].copy()
        curve[t - 1] = best_f
        nfe_hist[t - 1] = nfe

    info = {"population": X, "fitness": F} if return_population else {}
    return OptimizationResult(best_f, best_x, curve, nfe_hist, info)


def bwka_step(X, F, t, T, lb, ub, fobj, rng, p=0.9, cauchy="scalar"):
    """One BWKA iteration (attacking + migration, each with greedy selection).

    Updates ``X`` and ``F`` in place and returns them. ``t`` is 1-based.
    """
    pop, dim = X.shape
    leader = X[int(np.argmin(F))].copy()
    n = 0.05 * np.exp(-2.0 * (t / T) ** 2)

    for i in range(pop):
        r = rng.random()
        # --- Attacking behaviour -------------------------------------------
        if p < r:
            cand = X[i] + n * (1.0 + np.sin(r)) * X[i]
        else:
            cand = X[i] * (n * (2.0 * rng.random(dim) - 1.0) + 1.0)
        cand = np.clip(cand, lb, ub)
        fc = float(fobj(cand))
        if fc < F[i]:
            X[i], F[i] = cand, fc

        # --- Migration behaviour -------------------------------------------
        m = 2.0 * np.sin(r + np.pi / 2.0)
        s = rng.integers(pop)
        c = np.tan((rng.random(dim) - 0.5) * np.pi)  # standard Cauchy draws
        if cauchy == "scalar":
            c = c[-1]
        if F[i] < F[s]:
            cand = X[i] + c * (X[i] - leader)
        else:
            cand = X[i] + c * (leader - m * X[i])
        cand = np.clip(cand, lb, ub)
        fc = float(fobj(cand))
        if fc < F[i]:
            X[i], F[i] = cand, fc
    return X, F
