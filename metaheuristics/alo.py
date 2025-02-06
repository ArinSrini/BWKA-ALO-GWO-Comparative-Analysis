"""Ant Lion Optimizer (ALO).

Python port of the reference MATLAB code by S. Mirjalili (``matlab/ALO``,
BSD licence) for S. Mirjalili, "The Ant Lion Optimizer", Advances in
Engineering Software 83 (2015) 80-98. doi:10.1016/j.advengsoft.2015.01.010

Each ant performs two bounded random walks per iteration - one around an
antlion picked by roulette wheel and one around the elite - and moves to their
average (Eq. 2.13). The shrinking-trap ratio ``I`` follows Eq. (2.10)-(2.11).
The random walks of all ants are generated in one vectorised call instead of a
per-ant, per-dimension loop; the walks follow exactly the same distribution as
``Random_walk_around_antlion.m``.
"""

from __future__ import annotations

import numpy as np

from .core import OptimizationResult, as_bounds, evaluate, initialization, make_rng


def _trap_ratio(current_iter: int, max_iter: int) -> float:
    I = 1.0
    if current_iter > max_iter / 10:
        I = 1 + 100 * (current_iter / max_iter)
    if current_iter > max_iter / 2:
        I = 1 + 1000 * (current_iter / max_iter)
    if current_iter > max_iter * (3 / 4):
        I = 1 + 10000 * (current_iter / max_iter)
    if current_iter > max_iter * 0.9:
        I = 1 + 100000 * (current_iter / max_iter)
    if current_iter > max_iter * 0.95:
        I = 1 + 1000000 * (current_iter / max_iter)
    return I


def random_walks(centres: np.ndarray, lb, ub, max_iter: int, current_iter: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Position at step ``current_iter`` of a normalised random walk around each centre.

    Vectorised equivalent of ``Random_walk_around_antlion.m``: returns
    ``RW(current_iter, :)`` for every row of ``centres`` (shape ``(k, dim)``).
    """
    k, dim = centres.shape
    I = _trap_ratio(current_iter, max_iter)
    lo = np.broadcast_to(lb / I, (k, dim))
    hi = np.broadcast_to(ub / I, (k, dim))
    # Eq. (2.8)-(2.9): move the (shrunk) trap around the antlion
    lo = np.where(rng.random((k, 1)) < 0.5, lo + centres, -lo + centres)
    hi = np.where(rng.random((k, 1)) >= 0.5, hi + centres, -hi + centres)

    steps = np.where(rng.random((k, max_iter, dim)) > 0.5, 1, -1).astype(np.int16)
    walk = np.cumsum(steps, axis=1)
    a = np.minimum(walk.min(axis=1), 0)          # X = [0, cumsum(...)]
    b = np.maximum(walk.max(axis=1), 0)
    x_t = walk[:, current_iter - 2] if current_iter >= 2 else np.zeros((k, dim))
    denom = np.where(b - a == 0, 1, b - a)
    return (x_t - a) * (hi - lo) / denom + lo   # Eq. (2.7)


def _roulette(weights: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    acc = np.cumsum(weights)
    if not np.isfinite(acc[-1]) or acc[-1] <= 0:
        return np.zeros(size, dtype=int)  # MATLAB code falls back to index 1
    idx = np.searchsorted(acc, rng.random(size) * acc[-1], side="right")
    return np.minimum(idx, len(weights) - 1)


def alo(pop: int, max_iter: int, lb, ub, dim: int, fobj, seed=None) -> OptimizationResult:
    rng = make_rng(seed)
    lb, ub = as_bounds(lb, ub, dim)

    antlions = initialization(pop, dim, ub, lb, rng)
    ants = initialization(pop, dim, ub, lb, rng)
    fit = evaluate(fobj, antlions)
    nfe = pop

    order = np.argsort(fit)
    antlions, fit = antlions[order], fit[order]
    elite_x, elite_f = antlions[0].copy(), float(fit[0])

    curve = np.empty(max_iter)
    nfe_hist = np.empty(max_iter, dtype=np.int64)
    curve[0], nfe_hist[0] = elite_f, nfe

    for current_iter in range(2, max_iter + 1):
        # roulette on 1/f (as in the reference); guard f <= 0
        with np.errstate(divide="ignore"):
            w = 1.0 / np.where(fit > 0, fit, np.finfo(float).tiny)
        sel = _roulette(w, rng, pop)
        RA = random_walks(antlions[sel], lb, ub, max_iter, current_iter, rng)
        RE = random_walks(np.repeat(elite_x[None, :], pop, axis=0), lb, ub, max_iter,
                          current_iter, rng)
        ants = np.clip((RA + RE) / 2.0, lb, ub)
        ants_fit = evaluate(fobj, ants)
        nfe += pop

        both = np.vstack([antlions, ants])
        both_f = np.concatenate([fit, ants_fit])
        order = np.argsort(both_f, kind="stable")[:pop]
        antlions, fit = both[order], both_f[order]

        if fit[0] < elite_f:
            elite_x, elite_f = antlions[0].copy(), float(fit[0])
        antlions[0], fit[0] = elite_x, elite_f

        curve[current_iter - 1] = elite_f
        nfe_hist[current_iter - 1] = nfe

    return OptimizationResult(elite_f, elite_x, curve, nfe_hist)
