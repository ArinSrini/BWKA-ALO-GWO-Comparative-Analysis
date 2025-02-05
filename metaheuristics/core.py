"""Shared utilities: result container, initialisation and bound handling."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OptimizationResult:
    """Output of every optimizer in this package.

    Attributes
    ----------
    best_fitness : float
        Best objective value found.
    best_position : np.ndarray
        Position of the best solution, shape ``(dim,)``.
    curve : np.ndarray
        Best-so-far fitness after each iteration, shape ``(max_iter,)``.
    nfe : np.ndarray
        Cumulative number of function evaluations after each iteration, so
        curves can be compared on an equal-budget (x = NFE) axis as well.
    info : dict
        Algorithm-specific extras (e.g. the switch iteration of the hybrid).
    """

    best_fitness: float
    best_position: np.ndarray
    curve: np.ndarray
    nfe: np.ndarray
    info: dict = field(default_factory=dict)


def make_rng(seed=None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def as_bounds(lb, ub, dim):
    lb = np.broadcast_to(np.asarray(lb, dtype=float), (dim,)).copy()
    ub = np.broadcast_to(np.asarray(ub, dtype=float), (dim,)).copy()
    return lb, ub


def initialization(n: int, dim: int, ub, lb, rng: np.random.Generator) -> np.ndarray:
    """Uniform random initialisation inside ``[lb, ub]`` (as in the MATLAB code)."""
    return rng.random((n, dim)) * (ub - lb) + lb


def evaluate(fobj, X: np.ndarray) -> np.ndarray:
    """Evaluate a population, using the vectorised path when available."""
    try:
        f = np.asarray(fobj(X), dtype=float)
        if f.shape == (X.shape[0],):
            return f
    except Exception:  # pragma: no cover - fall back for scalar-only objectives
        pass
    return np.array([fobj(x) for x in X], dtype=float)
