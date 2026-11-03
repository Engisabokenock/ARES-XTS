"""Multivariate Hawkes: likelihood, recovery, stationarity constraint and residual tests."""

import numpy as np
import pytest

from ares.models import hawkes as H

TRUTH = H.HawkesParams(mu=[0.5, 0.3], alpha=[[0.6, 0.3], [0.2, 0.8]], beta=[2.0, 1.5])


def _direct_loglik(p, times, types, T):
    """O(n^2) likelihood straight from the definition, for checking the recursion."""
    ll = 0.0
    for m, (t, k) in enumerate(zip(times, types, strict=True)):
        past = slice(0, m)
        lam = p.mu[k] + np.sum(p.alpha[k, types[past]] * np.exp(-p.beta[k] * (t - times[past])))
        ll += np.log(lam)
    for i in range(p.dim):
        ll -= p.mu[i] * T + np.sum(p.alpha[i, types] / p.beta[i] * (1 - np.exp(-p.beta[i] * (T - times))))
    return ll


def test_recursive_loglik_matches_direct_sum():
    times, types = H.simulate(TRUTH, 200.0, np.random.default_rng(0))
    assert H.loglik(TRUTH, times, types, 200.0) == pytest.approx(_direct_loglik(TRUTH, times, types, 200.0), rel=1e-10)


def test_branching_matrix_and_stationary_rates():
    G = TRUTH.branching_matrix
    np.testing.assert_allclose(G, [[0.3, 0.15], [0.2 / 1.5, 0.8 / 1.5]])
    assert TRUTH.spectral_radius < 1
    rates = TRUTH.stationary_rates()
    np.testing.assert_allclose((np.eye(2) - G) @ rates, TRUTH.mu)


def test_simulated_rates_match_stationary_rates():
    T = 20_000.0
    times, types = H.simulate(TRUTH, T, np.random.default_rng(3))
    emp = np.bincount(types, minlength=2) / T
    np.testing.assert_allclose(emp, TRUTH.stationary_rates(), rtol=0.05)


@pytest.mark.slow
def test_fit_recovers_parameters_within_10_percent():
    T = 20_000.0
    times, types = H.simulate(TRUTH, T, np.random.default_rng(3))
    fit = H.fit(times, types, T, d=2)
    p = fit.params
    assert not fit.constrained
    np.testing.assert_allclose(p.mu, TRUTH.mu, rtol=0.10)
    np.testing.assert_allclose(p.alpha, TRUTH.alpha, rtol=0.10)
    np.testing.assert_allclose(p.beta, TRUTH.beta, rtol=0.10)
    assert fit.loglik >= H.loglik(TRUTH, times, types, T)  # the MLE beats the truth in-sample
    # Time-rescaling theorem: residuals are Exp(1).
    assert np.all(H.residual_ks_pvalues(p, times, types) > 0.01)


def test_residuals_reject_a_wrong_model():
    T = 5_000.0
    times, types = H.simulate(TRUTH, T, np.random.default_rng(5))
    poisson = H.HawkesParams(mu=np.bincount(types, minlength=2) / T, alpha=np.zeros((2, 2)), beta=[1.0, 1.0])
    assert np.all(H.residual_ks_pvalues(poisson, times, types) < 0.01)


def test_stationarity_constraint_is_enforced():
    # Near-critical truth: an unconstrained fit can land at rho >= rho_max.
    hot = H.HawkesParams(mu=[0.2, 0.2], alpha=[[1.5, 0.4], [0.4, 1.5]], beta=[2.0, 2.0])
    assert hot.spectral_radius == pytest.approx(0.95)
    T = 3_000.0
    times, types = H.simulate(hot, T, np.random.default_rng(9))
    fit = H.fit(times, types, T, d=2, rho_max=0.8)
    assert fit.constrained
    assert fit.params.spectral_radius <= 0.8 + 1e-6


def test_online_state_and_toxicity():
    p = H.HawkesParams(mu=[1.0] * 4, alpha=np.full((4, 4), 0.3), beta=[2.0] * 4)
    s = H.HawkesState(p)
    assert s.sell_toxicity() == pytest.approx(1.0)
    for i in range(10):
        s.on_event(0.01 * i, H.MARKET_SELL)
    assert s.sell_toxicity() > 2.0
    assert s.buy_toxicity() == pytest.approx(s.sell_toxicity())  # symmetric alpha here
    s.advance(100.0)
    assert s.sell_toxicity() == pytest.approx(1.0, abs=1e-9)
