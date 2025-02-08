import numpy as np
import pytest

from metaheuristics import ALGORITHMS, get_function
from metaheuristics.alo import random_walks
from metaheuristics.bwka import bwka

POP, ITERS, DIM = 15, 60, 5


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_contract(name):
    lb, ub, dim, f = get_function("F1", DIM)
    res = ALGORITHMS[name](POP, ITERS, lb, ub, dim, f, seed=3)
    assert res.curve.shape == (ITERS,)
    assert res.nfe.shape == (ITERS,)
    assert np.all(np.diff(res.curve) <= 1e-12), "best-so-far curve must be monotone"
    assert np.all(np.diff(res.nfe) > 0)
    assert res.best_fitness == pytest.approx(res.curve[-1])
    assert res.best_fitness == pytest.approx(f(res.best_position))
    assert np.all(res.best_position >= lb) and np.all(res.best_position <= ub)


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_improves_on_sphere(name):
    lb, ub, dim, f = get_function("F1", DIM)
    res = ALGORITHMS[name](POP, ITERS, lb, ub, dim, f, seed=0)
    assert res.best_fitness < 0.01 * res.curve[0]


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_seed_reproducibility(name):
    lb, ub, dim, f = get_function("F10", DIM)
    a = ALGORITHMS[name](POP, 30, lb, ub, dim, f, seed=42)
    b = ALGORITHMS[name](POP, 30, lb, ub, dim, f, seed=42)
    np.testing.assert_array_equal(a.curve, b.curve)


def test_bwka_cauchy_variants_differ_and_validate():
    lb, ub, dim, f = get_function("F1", DIM)
    s = bwka(POP, 30, lb, ub, dim, f, seed=1, cauchy="scalar")
    v = bwka(POP, 30, lb, ub, dim, f, seed=1, cauchy="vector")
    assert not np.array_equal(s.curve, v.curve)
    with pytest.raises(ValueError):
        bwka(POP, 30, lb, ub, dim, f, cauchy="nope")


def test_hybrid_switches_within_budget():
    lb, ub, dim, f = get_function("F10", DIM)
    res = ALGORITHMS["BWKA-PSO"](POP, 100, lb, ub, dim, f, seed=0, switch_frac=0.4)
    assert 1 <= res.info["switch_iter"] <= 40
    assert res.info["switch_reason"] in {"iteration", "stagnation"}


def test_alo_random_walk_stays_in_shrunk_trap():
    rng = np.random.default_rng(0)
    lb, ub = -np.ones(4) * 10, np.ones(4) * 10
    centres = np.zeros((200, 4))
    late = random_walks(centres, lb, ub, max_iter=500, current_iter=490, rng=rng)
    early = random_walks(centres, lb, ub, max_iter=500, current_iter=10, rng=rng)
    assert np.abs(late).max() < np.abs(early).max()   # trap shrinks over time (Eq. 2.10)
    assert np.abs(early).max() <= 10 + 1e-9
