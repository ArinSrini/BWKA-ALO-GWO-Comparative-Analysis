"""Benchmark suite used in the paper (Table of benchmark functions, F1-F12).

Every function is written to accept either a single solution of shape ``(d,)``
or a population of shape ``(n, d)`` and returns a scalar or an ``(n,)`` array.
All twelve functions have their global minimum ``f(x*) = 0`` at ``x* = 0``.

The optional ``shift`` argument of :func:`get_function` moves the optimum to a
random point inside the search box. This is used by the robustness experiment
(``experiments/run_shifted.py``) to check whether an optimizer is biased
toward the centre of the search space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Array = np.ndarray


def _as2d(x: Array) -> tuple[Array, bool]:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return x[None, :], True
    return x, False


def _ret(v: Array, single: bool):
    return float(v[0]) if single else v


def _idx(d: int) -> Array:
    return np.arange(1, d + 1, dtype=float)


def f1_sphere(x):
    x, s = _as2d(x)
    return _ret(np.sum(x**2, axis=1), s)


def f2_schwefel_222(x):
    x, s = _as2d(x)
    a = np.abs(x)
    return _ret(np.sum(a, axis=1) + np.prod(a, axis=1), s)


def f3_schwefel_12(x):
    x, s = _as2d(x)
    return _ret(np.sum(np.cumsum(x, axis=1) ** 2, axis=1), s)


def f4_schwefel_221(x):
    x, s = _as2d(x)
    return _ret(np.max(np.abs(x), axis=1), s)


def f5_weighted_quartic(x):
    x, s = _as2d(x)
    return _ret(np.sum(_idx(x.shape[1]) * x**4, axis=1), s)


def f6_sum_of_powers(x):
    x, s = _as2d(x)
    return _ret(np.sum(np.abs(x) ** _idx(x.shape[1]), axis=1), s)


def f7_weighted_sphere(x):
    x, s = _as2d(x)
    return _ret(np.sum(_idx(x.shape[1]) * x**2, axis=1), s)


def f8_mixed_powers(x):
    x, s = _as2d(x)
    d = x.shape[1]
    return _ret(np.sum(x**2 + 0.5 * d * x**2 + 0.5 * d * x**4, axis=1), s)


def f9_scaled_quartic(x):
    x, s = _as2d(x)
    d = x.shape[1]
    return _ret(np.sum(0.5 * d * x**4, axis=1), s)


def f10_rastrigin(x):
    x, s = _as2d(x)
    return _ret(np.sum(x**2 - 10.0 * np.cos(2 * np.pi * x) + 10.0, axis=1), s)


def f11_alpine(x):
    x, s = _as2d(x)
    return _ret(np.sum(np.abs(x * np.sin(x) + 0.1 * x), axis=1), s)


def f12_griewank(x):
    x, s = _as2d(x)
    i = _idx(x.shape[1])
    return _ret(np.sum(x**2, axis=1) / 4000.0 - np.prod(np.cos(x / np.sqrt(i)), axis=1) + 1.0, s)


@dataclass(frozen=True)
class Benchmark:
    name: str
    label: str
    func: Callable
    lb: float
    ub: float
    modality: str  # "unimodal" or "multimodal"


BENCHMARKS: dict[str, Benchmark] = {
    "F1": Benchmark("F1", "Sphere", f1_sphere, -100, 100, "unimodal"),
    "F2": Benchmark("F2", "Schwefel 2.22", f2_schwefel_222, -10, 10, "unimodal"),
    "F3": Benchmark("F3", "Schwefel 1.2 (cumulative sum)", f3_schwefel_12, -10, 10, "unimodal"),
    "F4": Benchmark("F4", "Schwefel 2.21 (max-abs)", f4_schwefel_221, -10, 10, "unimodal"),
    "F5": Benchmark("F5", "Weighted fourth power", f5_weighted_quartic, -1.28, 1.28, "unimodal"),
    "F6": Benchmark("F6", "Sum of different powers", f6_sum_of_powers, -1, 1, "unimodal"),
    "F7": Benchmark("F7", "Weighted sphere", f7_weighted_sphere, -10, 10, "unimodal"),
    "F8": Benchmark("F8", "Mixed power terms", f8_mixed_powers, -5, 10, "unimodal"),
    "F9": Benchmark("F9", "Scaled fourth power", f9_scaled_quartic, -100, 100, "unimodal"),
    "F10": Benchmark("F10", "Rastrigin", f10_rastrigin, -5.12, 5.12, "multimodal"),
    "F11": Benchmark("F11", "Alpine N.1 (sine-absolute)", f11_alpine, -10, 10, "multimodal"),
    "F12": Benchmark("F12", "Griewank", f12_griewank, -600, 600, "multimodal"),
}


def get_function(name: str, dim: int = 30, shift: Array | None = None):
    """Return ``(lb, ub, dim, fobj)`` in the same convention as the MATLAB code.

    ``shift`` (shape ``(dim,)``) relocates the optimum to ``x* = shift``.
    """
    b = BENCHMARKS[name]
    lb = np.full(dim, float(b.lb))
    ub = np.full(dim, float(b.ub))
    if shift is None:
        fobj = b.func
    else:
        shift = np.asarray(shift, dtype=float)

        def fobj(x, _f=b.func, _s=shift):
            return _f(np.asarray(x, dtype=float) - _s)

    return lb, ub, dim, fobj
