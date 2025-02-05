import numpy as np
import pytest

from metaheuristics import BENCHMARKS, get_function


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_global_minimum_is_zero_at_origin(name):
    lb, ub, dim, f = get_function(name, dim=30)
    assert f(np.zeros(dim)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_non_negative_and_vectorised(name):
    lb, ub, dim, f = get_function(name, dim=10)
    X = np.random.default_rng(0).uniform(lb, ub, (64, dim))
    batch = f(X)
    assert batch.shape == (64,)
    assert np.all(batch >= -1e-12)
    np.testing.assert_allclose(batch, [f(x) for x in X])


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_shift_moves_the_optimum(name):
    shift = np.random.default_rng(1).uniform(-0.5, 0.5, 5)
    _, _, _, f = get_function(name, dim=5, shift=shift)
    assert f(shift) == pytest.approx(0.0, abs=1e-12)
    assert f(np.zeros(5)) > 0


def test_known_values():
    _, _, _, rastrigin = get_function("F10", dim=2)
    assert rastrigin(np.array([1.0, 0.0])) == pytest.approx(1.0)
    _, _, _, sphere = get_function("F1", dim=3)
    assert sphere(np.array([1.0, 2.0, 2.0])) == pytest.approx(9.0)
    _, _, _, cumsum = get_function("F3", dim=3)
    assert cumsum(np.array([1.0, 1.0, 1.0])) == pytest.approx(1 + 4 + 9)
