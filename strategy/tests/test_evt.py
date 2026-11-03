"""Extreme value theory: GPD recovery, VaR/CVaR formulas, Kupiec test."""

import numpy as np
import pytest
from scipy import stats

from ares.models import evt


def test_gpd_recovers_known_parameters():
    rng = np.random.default_rng(0)
    exc = stats.genpareto.rvs(0.3, scale=1.0, size=20_000, random_state=rng)
    xi, beta = evt.fit_gpd(exc)
    assert xi == pytest.approx(0.3, abs=0.03)
    assert beta == pytest.approx(1.0, rel=0.05)


def test_var_matches_gpd_quantile_when_all_data_are_tail():
    # With u = 0 and n_u = n, VaR_p is the GPD quantile itself.
    xi, beta = 0.25, 2.0
    for p in (0.9, 0.99, 0.999):
        assert evt.gpd_var(p, 0.0, xi, beta, 1000, 1000) == pytest.approx(stats.genpareto.ppf(p, xi, scale=beta))


def test_cvar_matches_numerical_tail_mean():
    xi, beta, u, n, n_u = 0.2, 1.5, 3.0, 10_000, 250
    p = 0.99
    var = evt.gpd_var(p, u, xi, beta, n, n_u)
    # CVaR = E[X | X > VaR]; excess over VaR is GPD(xi, beta + xi (VaR - u)), mean scale / (1 - xi).
    want = var + (beta + xi * (var - u)) / (1 - xi)
    assert evt.gpd_cvar(p, u, xi, beta, n, n_u) == pytest.approx(want, rel=1e-12)


def test_xi_zero_limit_is_continuous():
    a = evt.gpd_var(0.99, 1.0, 1e-9, 1.0, 1000, 50)
    b = evt.gpd_var(0.99, 1.0, 1e-5, 1.0, 1000, 50)
    assert a == pytest.approx(b, rel=1e-4)


def test_tail_model_var_exceedance_rate_passes_kupiec():
    rng = np.random.default_rng(1)
    train = stats.t.rvs(df=4, size=50_000, random_state=rng)
    # One week of one-minute returns, the window the live check uses. Much longer
    # windows reject on the VaR's own estimation error rather than a wrong tail.
    test = stats.t.rvs(df=4, size=10_080, random_state=rng)
    tm = evt.TailModel.fit(train, 0.975)
    assert tm.xi > 0  # Student-t tails are heavy
    var99 = tm.var(0.99)
    assert var99 == pytest.approx(stats.t.ppf(0.99, df=4), rel=0.05)
    n_exc = int((test > var99).sum())
    _, pval = evt.kupiec_pof(n_exc, len(test), 0.01)
    assert pval > 0.01
    assert tm.cvar(0.99) > var99


def test_kupiec_rejects_bad_rate():
    _, pval = evt.kupiec_pof(300, 10_000, 0.01)  # 3% observed vs 1% expected
    assert pval < 1e-10


def test_standardisation_and_inventory_cap():
    r = np.array([0.01, -0.02, 0.03])
    np.testing.assert_allclose(evt.standardize(r, np.array([0.01, 0.01, 0.03])), [1.0, -2.0, 1.0])
    sig = evt.ewma_sigma(np.ones(5) * 0.01, halflife=10.0, init=0.01)
    np.testing.assert_allclose(sig, 0.01)
    # CVaR of 0.5% of price at 50k USDT: 20% of a 50 USDT limit allows 0.04 BTC.
    assert evt.inventory_cap_from_cvar(0.005, 50_000.0, 50.0) == pytest.approx(0.04)
