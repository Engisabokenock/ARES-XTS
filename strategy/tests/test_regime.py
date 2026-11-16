"""Regime-switching jump-diffusion HMM.

Covers: emission formulas (exact Poisson and first-order), the first-order
approximation error, log-space stability, convergence monitoring, recovery of
known parameters (volatilities, transition matrix, jump intensities with
standard errors), out-of-sample classification, identifiability (separation,
multi-start agreement, choice of the number of states) and robustness to
outliers, heavy-tailed noise and exact-zero returns.
"""

import math
import warnings

import numpy as np
import pytest
from scipy import stats

from ares.models import regime as R

A3 = [[0.995, 0.004, 0.001], [0.01, 0.985, 0.005], [0.01, 0.02, 0.97]]

# Calm / volatile / liquidation with realistic, rare calm jumps.
TRUTH = R.JumpHMMParams(
    mu=[0.0, 0.0, -2.0],
    sigma=[2.0, 6.0, 20.0],
    lam=[0.02, 0.2, 2.0],
    mu_j=[0.0, 0.0, -5.0],
    sigma_j=[2.0, 5.0, 15.0],
    A=A3,
    pi0=[1 / 3] * 3,
)
# Jumps large and frequent enough in every state for their intensity to be identifiable.
JUMPS = R.JumpHMMParams(
    mu=[0.0, 0.0, -5.0],
    sigma=[2.0, 6.0, 20.0],
    lam=[0.5, 1.0, 2.0],
    mu_j=[0.0, 0.0, -10.0],
    sigma_j=[4.0, 10.0, 30.0],
    A=A3,
    pi0=[1 / 3] * 3,
)


def _npdf(x, m, v):
    return math.exp(-((x - m) ** 2) / (2 * v)) / math.sqrt(2 * math.pi * v)


# ---------------------------------------------------------------- emission


def test_poisson_emission_matches_formula_to_10_decimals():
    xs = np.array([-60.0, -4.2, -0.3, 0.0, 0.7, 5.5, 45.0])
    p = TRUTH.copy(lam=np.array([0.5, 3.0, 20.0]))  # lam dt up to 2: several jumps per interval
    got = R.emission_density(xs, p)
    for t, x in enumerate(xs):
        for i in range(3):
            ld = p.lam[i] * p.dt
            want = sum(
                stats.poisson.pmf(n, ld)
                * _npdf(x, p.mu[i] * p.dt + n * p.mu_j[i], p.sigma[i] ** 2 * p.dt + n * p.sigma_j[i] ** 2)
                for n in range(60)
            )
            assert got[t, i] == pytest.approx(want, rel=1e-10, abs=1e-300)


def test_first_order_emission_matches_design_formula():
    p = TRUTH.copy(jump_model="first_order")
    xs = np.array([-30.0, -0.3, 0.0, 5.5, 25.0])
    got = R.emission_density(xs, p)
    for t, x in enumerate(xs):
        for i in range(3):
            q = p.lam[i] * p.dt
            want = (1 - q) * _npdf(x, p.mu[i] * p.dt, p.sigma[i] ** 2 * p.dt) + q * _npdf(
                x, p.mu[i] * p.dt + p.mu_j[i], p.sigma[i] ** 2 * p.dt + p.sigma_j[i] ** 2
            )
            assert got[t, i] == pytest.approx(want, rel=1e-10, abs=1e-300)


@pytest.mark.parametrize("model", R.JUMP_MODELS)
def test_emission_integrates_to_one(model):
    grid = np.linspace(-400, 400, 800_001)
    dens = R.emission_density(grid, TRUTH.copy(jump_model=model))
    np.testing.assert_allclose(np.trapezoid(dens, grid, axis=0), 1.0, atol=1e-6)


def test_poisson_truncation_keeps_the_tail_below_1e_12():
    for lam in (0.02, 2.0, 20.0, 45.0):
        p = TRUTH.copy(lam=np.array([lam, lam, lam]))
        n = R.max_jumps(p)
        assert stats.poisson.sf(n, lam * p.dt) < 1e-12 or n == R.MAX_JUMPS_CAP
        np.testing.assert_allclose(np.exp(R.jump_log_weights(p)).sum(axis=1), 1.0)


def test_first_order_jump_probability_is_capped():
    p = TRUTH.copy(lam=np.array([100.0, 100.0, 100.0]), jump_model="first_order")  # lam dt = 10 -> 0.5
    np.testing.assert_allclose(np.exp(R.jump_log_weights(p)), 0.5)


def test_first_order_approximation_error_is_quantified():
    errs = [R.jump_approximation_error(TRUTH.copy(lam=np.full(3, lam)), 2) for lam in (0.02, 0.5, 2.0, 5.0)]
    tv = [e["tv_distance"] for e in errs]
    assert tv == sorted(tv)  # grows with lam dt
    assert tv[0] < 1e-5  # lam dt = 0.002: negligible
    assert tv[2] > 5e-3  # lam dt = 0.2: one interval in ~60 is mis-weighted
    for e in errs:
        assert e["p_zero_exact"] == pytest.approx(math.exp(-e["lam_dt"]))
        assert e["p_one_exact"] == pytest.approx(e["lam_dt"] * math.exp(-e["lam_dt"]))
    assert errs[3]["p_one_first_order"] == 0.5  # capped, while the exact P(N >= 2) is already large
    assert errs[3]["p_two_or_more_exact"] > 0.09


def test_simulated_moments_match_the_poisson_model():
    one = R.JumpHMMParams(mu=[5.0], sigma=[3.0], lam=[4.0], mu_j=[-2.0], sigma_j=[6.0], A=[[1.0]], pi0=[1.0])
    x, _ = R.simulate(one, 400_000, np.random.default_rng(0))
    ld = one.lam[0] * one.dt
    assert x.mean() == pytest.approx(one.mu[0] * one.dt + ld * one.mu_j[0], abs=0.01)
    assert x.var() == pytest.approx(
        one.sigma[0] ** 2 * one.dt + ld * (one.sigma_j[0] ** 2 + one.mu_j[0] ** 2), rel=0.01
    )


# ---------------------------------------------------------------- filtering and numerical stability


def test_online_filter_matches_batch_filter():
    x, _ = R.simulate(TRUTH, 500, np.random.default_rng(1))
    batch, ll = R.forward_filter(x, TRUTH)
    online = R.OnlineRegimeFilter(TRUTH)
    ll_online = 0.0
    for t, xt in enumerate(x):
        ll_online += online.predictive_logpdf(xt)
        np.testing.assert_allclose(online.step(xt), batch[t], atol=1e-10)
    assert ll_online == pytest.approx(ll, rel=1e-10)


def test_forward_backward_consistency():
    x, _ = R.simulate(TRUTH, 2000, np.random.default_rng(2))
    gamma, xi, ll = R.forward_backward(x, TRUTH)
    filt, ll_f = R.forward_filter(x, TRUTH)
    assert ll == pytest.approx(ll_f, rel=1e-12)
    np.testing.assert_allclose(gamma.sum(axis=1), 1.0, atol=1e-12)
    assert xi.sum() == pytest.approx(len(x) - 1, rel=1e-9)
    np.testing.assert_allclose(gamma[-1], filt[-1], atol=1e-10)


def test_log_space_stability_on_extreme_inputs():
    x = np.array([0.0, 1e6, -1e6, 0.0, 1e-300, 3e4, -0.5])
    for p in (TRUTH, TRUTH.copy(sigma=np.array([1e-4, 1e-3, 1e-2]), sigma_j=np.array([1e-3, 1e-3, 1e-3]))):
        pi, ll = R.forward_filter(x, p)
        assert np.all(np.isfinite(pi)) and np.isfinite(ll)
        np.testing.assert_allclose(pi.sum(axis=1), 1.0, atol=1e-12)
        gamma, xi, ll2 = R.forward_backward(x, p)
        assert np.all(np.isfinite(gamma)) and np.all(np.isfinite(xi)) and ll2 == pytest.approx(ll, rel=1e-12)
    pi, _ = R.forward_filter(x, TRUTH)
    assert pi[1].argmax() == 2  # a huge move is the violent state
    # A long series does not underflow: the log-likelihood scales with its length.
    long_x, _ = R.simulate(TRUTH, 200_000, np.random.default_rng(3))
    _, ll_long = R.forward_filter(long_x, TRUTH)
    assert np.isfinite(ll_long) and -10 < ll_long / len(long_x) < 0


def test_rejects_non_finite_or_too_short_input():
    with pytest.raises(ValueError):
        R.forward_filter(np.array([0.0, np.nan, 1.0]), TRUTH)
    with pytest.raises(ValueError):
        R.fit(np.array([0.0, np.inf] * 100))
    with pytest.raises(ValueError):
        R.fit(np.zeros(30), n_states=3)


# ---------------------------------------------------------------- convergence monitoring


@pytest.mark.parametrize("model", R.JUMP_MODELS)
def test_em_is_monotone_and_reports_convergence(model):
    x, _ = R.simulate(TRUTH.copy(jump_model=model), 4000, np.random.default_rng(11))
    res = R.fit(x, jump_model=model, max_iter=400)
    hist = np.asarray(res.objective_history)
    assert res.converged and res.monotone
    assert np.all(np.diff(hist) >= -1e-8 * np.abs(hist[:-1]))
    assert len(hist) == res.n_iter + 1
    assert np.all(np.diff(res.params.sigma) > 0)  # sorted calm -> violent
    assert res.params.sigma.min() >= res.sigma_floor


def test_transition_prior_keeps_unseen_transitions_possible():
    # The truth never goes calm -> violent directly, so that transition count is ~0 in the data.
    A = np.array([[0.99, 0.01, 0.0], [0.02, 0.96, 0.02], [0.0, 0.05, 0.95]])
    truth = TRUTH.copy(A=A)
    x, _ = R.simulate(truth, 4000, np.random.default_rng(21))
    ml = R.fit(x, init=truth, transition_prior=0.0, max_iter=60, warn=False)
    c = 1.0
    res = R.fit(x, init=truth, transition_prior=c, max_iter=60, warn=False)
    assert ml.params.A[0, 2] < 1e-6  # maximum likelihood: effectively impossible
    assert res.params.A.min() >= c / (len(x) - 1 + 3 * c)  # the prior's guaranteed floor
    np.testing.assert_allclose(res.params.A.sum(axis=1), 1.0)
    assert res.monotone and np.all(np.diff(res.objective_history) >= -1e-8 * np.abs(res.objective_history[:-1]))
    # Well-observed transitions barely move.
    assert abs(res.params.A[1, 1] - ml.params.A[1, 1]) < 0.01
    with pytest.raises(ValueError):
        R.fit(x, transition_prior=-1.0)


def test_non_convergence_is_reported_not_hidden():
    x, _ = R.simulate(TRUTH, 3000, np.random.default_rng(12))
    with pytest.warns(R.ConvergenceWarning):
        res = R.fit(x, max_iter=2)
    assert not res.converged and res.n_iter == 2 and len(res.loglik_history) == 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R.fit(x, max_iter=2, warn=False)  # can be silenced explicitly


def test_one_state_model_and_params_roundtrip():
    x, _ = R.simulate(TRUTH, 3000, np.random.default_rng(13))
    res = R.fit(x, n_states=1)
    assert res.converged and res.params.A.shape == (1, 1) and res.params.A[0, 0] == 1.0
    back = R.JumpHMMParams.from_dict(TRUTH.to_dict())
    np.testing.assert_allclose(back.A, TRUTH.A)
    assert back.dt == TRUTH.dt and back.jump_model == "poisson"


# ---------------------------------------------------------------- recovery (slow)


@pytest.fixture(scope="module")
def truth_fit():
    x, z = R.simulate(TRUTH, 30_000, np.random.default_rng(7))
    return x, z, R.fit(x)


@pytest.fixture(scope="module")
def jumps_fit():
    x, z = R.simulate(JUMPS, 50_000, np.random.default_rng(3))
    return x, z, R.fit(x)


@pytest.mark.slow
def test_recovers_volatilities_and_converges(truth_fit):
    _, _, res = truth_fit
    assert res.converged and res.monotone and res.max_decrease == 0.0
    np.testing.assert_allclose(res.params.sigma, TRUTH.sigma, rtol=0.05)


@pytest.mark.slow
def test_recovers_the_transition_matrix(truth_fit):
    _, _, res = truth_fit
    A = res.params.A
    np.testing.assert_allclose(A.sum(axis=1), 1.0)
    assert np.max(np.abs(A - np.asarray(A3))) < 0.01
    np.testing.assert_allclose(res.params.mean_dwell_s(), TRUTH.mean_dwell_s(), rtol=0.25)


@pytest.mark.slow
def test_recovers_jump_intensities_within_their_standard_errors(jumps_fit):
    x, _, res = jumps_fit
    p = res.params
    np.testing.assert_allclose(p.lam, JUMPS.lam, rtol=0.20)
    np.testing.assert_allclose(p.sigma_j, JUMPS.sigma_j, rtol=0.15)
    for i in range(3):
        se = R.log_param_se(x, p, i)["lam"]
        z = np.log(p.lam[i] / JUMPS.lam[i]) / se
        assert se < 0.1 and abs(z) < 3, (i, se, z)


@pytest.mark.slow
def test_weakly_identified_jump_intensity_is_flagged(truth_fit):
    """Rare, small calm-state jumps blend into the diffusion: the estimate is
    poor, and the standard error says so rather than reporting a false fact."""
    x, _, res = truth_fit
    se0 = R.log_param_se(x, res.params, 0)["lam"]
    assert se0 > 0.3
    assert abs(np.log(res.params.lam[0] / TRUTH.lam[0])) < 3 * se0  # wrong, but within its stated uncertainty
    se2 = R.log_param_se(x, res.params, 2)["lam"]
    assert se2 < 0.2  # the liquidation state's intensity is well determined


@pytest.mark.slow
def test_out_of_sample_regime_classification(truth_fit):
    _, _, res = truth_fit
    x_new, z_new = R.simulate(TRUTH, 30_000, np.random.default_rng(99))  # data the fit never saw
    causal, _ = R.forward_filter(x_new, res.params)
    smoothed, _, _ = R.forward_backward(x_new, res.params)
    assert (causal.argmax(axis=1) == z_new).mean() > 0.90
    assert (smoothed.argmax(axis=1) == z_new).mean() > 0.93


# ---------------------------------------------------------------- identifiability (slow)


@pytest.mark.slow
def test_states_are_separated(truth_fit):
    x, _, res = truth_fit
    ov = R.state_overlap(res.params)
    assert ov[0, 2] < 0.3 and ov[0, 1] < 0.7 and ov[1, 2] < 0.7
    gamma, _, _ = R.forward_backward(x, res.params)
    assert gamma.max(axis=1).mean() > 0.95


@pytest.mark.slow
def test_multistart_fits_agree():
    x, _ = R.simulate(TRUTH, 15_000, np.random.default_rng(21))
    ms = R.fit_multistart(x, n_starts=4, rng=np.random.default_rng(5))
    assert ms.n_agreeing >= 2
    assert ms.sigma_spread < 0.02


@pytest.mark.slow
def test_out_of_sample_likelihood_selects_three_states():
    x, _ = R.simulate(TRUTH, 24_000, np.random.default_rng(31))
    sel = R.select_n_states(x, candidates=(1, 2, 3, 4))
    oos = {row["n_states"]: row["oos_loglik_per_obs"] for row in sel["table"]}
    assert sel["selected"] == 3, oos
    assert oos[3] > oos[2] + 0.01 > oos[1] + 0.02


# ---------------------------------------------------------------- robustness (slow)


@pytest.mark.slow
def test_extreme_outliers_are_contained_in_the_violent_state(truth_fit):
    """30 moves of 300-1000 bps (20-60 jump standard deviations).

    Known limitation, pinned here: Gaussian jump sizes cannot absorb such
    moves, so the violent state's volatility stretches (by about 30% in this
    case). Corrupt prints should be removed by the data-quality layer before
    fitting. What must hold: the other states are untouched, the outliers are
    labelled violent, and the fit stays finite and converges.
    """
    x, z, _ = truth_fit
    rng = np.random.default_rng(41)
    idx = rng.choice(len(x), 30, replace=False)
    xo = x.copy()
    xo[idx] = rng.choice([-1.0, 1.0], 30) * rng.uniform(300, 1000, 30)
    res = R.fit(xo)
    assert res.converged and res.monotone and np.isfinite(res.loglik)
    np.testing.assert_allclose(res.params.sigma[:2], TRUTH.sigma[:2], rtol=0.05)
    assert TRUTH.sigma[2] <= res.params.sigma[2] < 1.5 * TRUTH.sigma[2]
    gamma, _, _ = R.forward_backward(xo, res.params)
    assert (gamma[idx].argmax(axis=1) == 2).mean() > 0.9
    keep = np.setdiff1d(np.arange(len(x)), idx)
    causal, _ = R.forward_filter(xo, res.params)
    assert (causal.argmax(axis=1)[keep] == z[keep]).mean() > 0.9


@pytest.mark.slow
def test_robust_to_heavy_tailed_noise():
    x, z = R.simulate(TRUTH, 20_000, np.random.default_rng(42))
    noisy = x + 0.2 * stats.t.rvs(df=3, size=len(x), random_state=np.random.default_rng(43))
    res = R.fit(noisy)
    assert res.converged and res.monotone and np.all(np.isfinite(res.params.sigma))
    causal, _ = R.forward_filter(noisy, res.params)
    assert (causal.argmax(axis=1) == z).mean() > 0.85


@pytest.mark.slow
def test_exact_zero_returns_do_not_collapse_a_state():
    """100 ms microprice returns are often exactly zero; quantise to 1 bps to get ~40% zeros."""
    x, z = R.simulate(TRUTH, 20_000, np.random.default_rng(44))
    q = np.round(x)
    assert (q == 0).mean() > 0.35
    res = R.fit(q)
    assert res.converged and res.monotone and np.isfinite(res.loglik)
    assert res.params.sigma.min() >= res.sigma_floor
    causal, _ = R.forward_filter(q, res.params)
    assert (causal.argmax(axis=1) == z).mean() > 0.8


# ---------------------------------------------------------------- multi-sequence fitting and the live filter


def test_sufficient_statistics_add_across_sequences():
    x, _ = R.simulate(TRUTH, 4000, np.random.default_rng(41))
    a, b = x[:2500], x[2500:]
    both = R._accumulate([a, b], TRUTH)
    sa, sb = R._accumulate([a], TRUTH), R._accumulate([b], TRUTH)
    for f in ("S0", "S1", "S2", "xi", "gamma0", "occupancy"):
        np.testing.assert_allclose(getattr(both, f), getattr(sa, f) + getattr(sb, f), rtol=1e-12)
    assert both.loglik == pytest.approx(sa.loglik + sb.loglik, rel=1e-12)
    # Two sequences are not one: no transition is counted across the boundary.
    joined = R._accumulate([x], TRUTH)
    assert joined.xi.sum() == pytest.approx(both.xi.sum() + 1.0, rel=1e-9)


def test_fit_on_one_sequence_equals_fit_sequences():
    x, _ = R.simulate(TRUTH, 3000, np.random.default_rng(42))
    a = R.fit(x, max_iter=20, warn=False)
    b = R.fit_sequences([x], max_iter=20, warn=False)
    np.testing.assert_allclose(a.params.sigma, b.params.sigma, rtol=1e-12)
    assert a.loglik_history == pytest.approx(b.loglik_history, rel=1e-12)
    with pytest.raises(TypeError):
        R.fit_sequences(x)  # one array is not a list of sequences


def test_fit_sequences_is_monotone_over_many_short_segments():
    rng = np.random.default_rng(43)
    xs = [R.simulate(TRUTH, int(n), rng)[0] for n in rng.integers(200, 2000, 12)]
    res = R.fit_sequences(xs, max_iter=60, warn=False)
    assert res.monotone
    assert np.all(np.diff(res.params.sigma) > 0)


def test_filter_step_is_fast():
    """README target for the online filter: under 50 microseconds per 100 ms step in Python."""
    import time

    x, _ = R.simulate(TRUTH, 6000, np.random.default_rng(44))
    best = float("inf")
    for _ in range(3):
        f = R.OnlineRegimeFilter(TRUTH)
        t = time.perf_counter()
        for v in x:
            f.step(v)
        best = min(best, (time.perf_counter() - t) / len(x))
    assert best < 50e-6, f"{best * 1e6:.1f} us per step"


def test_fast_filter_survives_impossible_transitions():
    """A zero in A and an observation only the unreachable state explains: the log-space fallback."""
    p = TRUTH.copy(A=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], pi0=[1.0, 0.0, 0.0])
    f = R.OnlineRegimeFilter(p)
    f.step(0.1)
    pi = f.step(1e4)  # astronomically unlikely under the calm state, but not impossible
    assert np.all(np.isfinite(pi)) and pi.sum() == pytest.approx(1.0)


@pytest.mark.slow
def test_twenty_random_starts_agree():
    """Identifiability: the starts that reach the best likelihood agree on every volatility."""
    x, _ = R.simulate(TRUTH, 20_000, np.random.default_rng(45))
    ms = R.fit_multistart_sequences([x[:10_000], x[10_000:]], n_starts=20, rng=np.random.default_rng(9))
    assert len(ms.logliks) == 20
    assert ms.n_agreeing >= 10, ms.logliks
    assert ms.sigma_spread < 0.02
    np.testing.assert_allclose(ms.best.params.sigma, TRUTH.sigma, rtol=0.08)


@pytest.mark.slow
def test_held_out_sequences_select_three_states():
    rng = np.random.default_rng(46)
    train = [R.simulate(TRUTH, 6000, rng)[0] for _ in range(3)]
    test = [R.simulate(TRUTH, 6000, rng)[0] for _ in range(2)]
    sel = R.select_n_states_sequences(train, test, candidates=(2, 3, 4))
    assert sel["selected"] == 3, [(r["n_states"], r["oos_loglik_per_obs"]) for r in sel["table"]]
