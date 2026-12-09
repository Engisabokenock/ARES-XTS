"""Almgren–Chriss unwinding (execution/almgren_chriss.py, engine/include/ares/unwind.hpp):
the closed form, its optimality, its limits, the whole-lot slicing, and the C++ schedule
being the same function."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ares.execution import almgren_chriss as AC


def test_closed_form_and_limits():
    k = AC.kappa(0.001, 5.0, 10.0)
    assert k == pytest.approx(math.sqrt(0.001 * 25.0 / 10.0))
    assert AC.kappa(0.0, 5.0, 10.0) == 0.0  # risk-neutral
    T = 30.0
    assert AC.fraction(0.0, T, k) == 1.0 and AC.fraction(T, T, k) == 0.0 and AC.fraction(T + 1, T, k) == 0.0
    t = 12.0
    assert AC.fraction(t, T, k) == pytest.approx(math.sinh(k * (T - t)) / math.sinh(k * T))
    assert AC.fraction(t, T, 0.0) == pytest.approx(1 - t / T)  # straight line when kappa -> 0
    assert AC.fraction(t, T, 1e-12) == pytest.approx(1 - t / T)
    assert AC.fraction(t, T, 100.0) == pytest.approx(math.exp(-100.0 * t), abs=1e-300)  # no overflow
    x = AC.trajectory(1.0, T, k, 300)
    assert np.all(np.diff(x) <= 1e-15)  # sells monotonically
    # More risk aversion front-loads the selling.
    assert AC.fraction(5.0, T, 0.2) < AC.fraction(5.0, T, 0.05) < AC.fraction(5.0, T, 0.0)


@settings(max_examples=40, deadline=None)
@given(
    lam=st.floats(1e-5, 1e-1),
    sigma=st.floats(0.5, 50.0),
    eta=st.floats(0.1, 100.0),
    n=st.integers(5, 60),
    seed=st.integers(0, 2**31 - 1),
)
def test_discrete_optimum_minimises_the_objective(lam, sigma, eta, n, seed):
    T, X = 30.0, 0.01
    tau = T / n
    best = AC.discrete_optimum(X, T, n, eta, sigma, lam)
    f0 = AC.objective(best, tau, eta, sigma, lam)
    rng = np.random.default_rng(seed)
    for _ in range(5):  # any perturbation of the interior holdings costs more
        y = best.copy()
        y[1:-1] += rng.normal(0, X * 0.01, n - 1)
        assert AC.objective(y, tau, eta, sigma, lam) >= f0 - 1e-15 * max(1.0, abs(f0))
    # The first-order conditions hold exactly: eta (x_{j-1} - 2 x_j + x_{j+1}) / tau^2 = lam sigma^2 x_j.
    lhs = eta * (best[:-2] - 2 * best[1:-1] + best[2:]) / tau**2
    assert np.allclose(lhs, lam * sigma**2 * best[1:-1], rtol=1e-6, atol=1e-12)


def test_slices_are_whole_lots_and_sum_to_the_position():
    lot = 1e-5
    s = AC.slices(0.00123, 30.0, 0.1, 30, lot)
    assert s.sum() == pytest.approx(0.00123, abs=1e-12)
    assert np.allclose(np.round(s / lot), s / lot, atol=1e-6)
    assert (s >= 0).all()
    assert s[0] >= s[len(s) // 2]  # front-loaded


def test_cpp_schedule_is_the_same_function(library):
    for lam, sigma, eta in [(0.001, 5.0, 10.0), (0.0, 5.0, 10.0), (1.0, 50.0, 0.1), (1e-6, 0.1, 100.0)]:
        k_py = AC.kappa(lam, sigma, eta)
        k_cpp = library.ac_kappa(lam, sigma, eta)
        assert k_cpp == pytest.approx(k_py, rel=1e-14, abs=0.0)
        for T in (0.0, 1.0, 30.0, 600.0):
            for t in (-1.0, 0.0, 0.5, 7.0, 29.9, 30.0, 1000.0):
                assert library.ac_fraction(t, T, k_py) == pytest.approx(AC.fraction(t, T, k_py), rel=1e-12, abs=1e-300)
