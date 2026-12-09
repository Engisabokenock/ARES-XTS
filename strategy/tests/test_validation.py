"""Statistical validation toolkit: splits, bootstrap, DSR, PBO, multiple testing, registry."""

import math

import numpy as np
import pytest

from ares.validation import bootstrap as B
from ares.validation import dsr, multitest, pbo
from ares.validation.registry import TrialRegistry
from ares.validation.walk_forward import purged_kfold, purged_walk_forward


def test_walk_forward_never_trains_on_the_future():
    splits = list(purged_walk_forward(1000, n_splits=4, label_horizon=10))
    assert len(splits) == 4
    for train, test in splits:
        assert train.max() < test.min() - 10 + 1  # purge gap of label_horizon samples
    tests = np.concatenate([t for _, t in splits])
    assert len(np.unique(tests)) == len(tests)  # test blocks do not overlap


def test_purged_kfold_purge_and_embargo():
    for train, test in purged_kfold(100, 5, label_horizon=3, embargo=2):
        t0, t1 = test.min(), test.max() + 1
        assert not np.any((train >= t0 - 3) & (train < t1 + 2))


def test_block_bootstrap_ci_covers_and_excludes_zero():
    rng = np.random.default_rng(0)
    edge = rng.normal(0.1, 1.0, 5000)
    est, lo, hi = B.block_bootstrap_ci(edge, np.mean, block=20, n_boot=500, rng=rng)
    assert lo < est < hi and lo > 0
    noise = rng.normal(0.0, 1.0, 5000)
    noise -= noise.mean()  # zero edge by construction, so the interval must cover 0
    _, lo, hi = B.block_bootstrap_ci(noise, np.mean, block=20, n_boot=500, rng=rng)
    assert lo < 0 < hi


def test_block_bootstrap_widens_for_autocorrelated_series():
    rng = np.random.default_rng(1)
    e = rng.normal(size=20_000)
    ar = np.empty_like(e)
    ar[0] = e[0]
    for t in range(1, len(e)):
        ar[t] = 0.9 * ar[t - 1] + e[t]
    iid_width = np.subtract(*B.block_bootstrap_ci(ar, block=1, n_boot=400, rng=rng)[2:0:-1])
    blk_width = np.subtract(*B.block_bootstrap_ci(ar, block=200, n_boot=400, rng=rng)[2:0:-1])
    assert blk_width > 2.5 * iid_width  # true long-run sd is ~4.4x the iid one


def test_paired_improvement():
    rng = np.random.default_rng(2)
    base = rng.normal(0.0, 1.0, 4000)
    better = base + 0.1 + rng.normal(0.0, 0.2, 4000)
    assert B.paired_improvement_lower_bound(better, base, block=20, n_boot=500, rng=rng) > 0
    assert B.paired_improvement_pvalue(better, base, block=20, n_boot=500, rng=rng) < 0.01
    same = base + rng.normal(0.0, 0.2, 4000)
    assert B.paired_improvement_lower_bound(same, base, block=20, n_boot=500, rng=rng) < 0


def test_expected_max_sharpe_grows_with_trials():
    assert dsr.expected_max_sharpe(0.01, 1) == 0.0
    s10, s1000 = dsr.expected_max_sharpe(0.01, 10), dsr.expected_max_sharpe(0.01, 1000)
    assert 0 < s10 < s1000
    # Known value: N = 100, V = 1 gives SR0 of about 2.53 (Bailey and López de Prado, 2014).
    assert dsr.expected_max_sharpe(1.0, 100) == pytest.approx(2.53, abs=0.01)


def test_probabilistic_sharpe_reference_values():
    assert dsr.probabilistic_sharpe(0.1, 0.1, 1000) == pytest.approx(0.5)
    assert dsr.probabilistic_sharpe(0.1, 0.0, 1000) > 0.99
    # Negative skew and fat tails lower confidence.
    assert dsr.probabilistic_sharpe(0.1, 0.0, 300, skew=-2.0, kurt=10.0) < dsr.probabilistic_sharpe(0.1, 0.0, 300)


def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(3)
    r = rng.normal(0.05, 1.0, 2000)
    few = dsr.deflated_sharpe(r, rng.normal(0.0, 0.02, 2))
    many = dsr.deflated_sharpe(r, rng.normal(0.0, 0.02, 1000))
    assert many < few


def test_pbo_high_for_noise_low_for_real_edge():
    rng = np.random.default_rng(4)
    noise = rng.normal(0.0, 1.0, (1600, 30))
    p_noise, _ = pbo.pbo_cscv(noise, n_blocks=10)
    assert 0.3 < p_noise < 0.8
    real = noise.copy()
    real[:, 7] += 0.15  # one configuration has a genuine edge
    p_real, _ = pbo.pbo_cscv(real, n_blocks=10)
    assert p_real < 0.1


def test_holm_and_bh_against_textbook_example():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    adj, rej = multitest.holm(p)
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert rej.tolist() == [True, False, False, True]
    adj, rej = multitest.benjamini_hochberg(p)
    np.testing.assert_allclose(adj, [0.02, 0.04, 0.04, 0.02])
    assert rej.all()


def test_registry_counts_every_trial(tmp_path):
    reg = TrialRegistry(tmp_path / "trials.sqlite")
    for g in (0.01, 0.05, 0.1):
        reg.log("gamma_grid", {"gamma": g}, sharpe=g * 10, max_dd=0.02)
    reg.log("other", {"x": 1}, sharpe=0.0)
    assert reg.n_trials("gamma_grid") == 3
    assert reg.n_trials() == 4
    np.testing.assert_allclose(reg.sharpes("gamma_grid"), [0.1, 0.5, 1.0])


# ---------------------------------------------------------------- M5: hand-computed DSR and PBO, SQLite registry


def test_dsr_against_a_hand_computation():
    """SR0 and the probabilistic Sharpe ratio from the formulas, with the standard library's normal."""
    from statistics import NormalDist

    nd = NormalDist()
    var_sr, n = 0.01, 10
    z1, z2 = nd.inv_cdf(1 - 1 / n), nd.inv_cdf(1 - 1 / (n * math.e))
    sr0 = math.sqrt(var_sr) * ((1 - dsr.EULER_GAMMA) * z1 + dsr.EULER_GAMMA * z2)
    # By hand: z1 = 1.281552, z2 = 1.789242 -> SR0 = 0.1 (0.422784 * 1.281552 + 0.577216 * 1.789242) = 0.157460
    assert sr0 == pytest.approx(0.157460, abs=1e-6)
    assert dsr.expected_max_sharpe(var_sr, n) == pytest.approx(sr0, rel=1e-12)
    # PSR for SR = 0.2 over 250 observations, skew -0.5, kurtosis 5:
    sr, T, g3, g4 = 0.2, 250, -0.5, 5.0
    z = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    assert dsr.probabilistic_sharpe(sr, sr0, T, g3, g4) == pytest.approx(nd.cdf(z), rel=1e-12)
    # z = (0.2 - 0.157460) sqrt(249) / sqrt(1 + 0.1 + 0.04) = 0.042540 * 15.7797 / 1.067708 = 0.628704
    assert z == pytest.approx(0.628704, abs=1e-6)
    assert nd.cdf(z) == pytest.approx(0.735229, abs=1e-6)
    # Full pipeline on returns: the same number from its own moments.
    rng = np.random.default_rng(3)
    r = rng.normal(0.05, 1.0, 400)
    trials = np.array([0.05, 0.1, 0.15, 0.0, -0.05])
    from scipy import stats

    want = dsr.probabilistic_sharpe(
        r.mean() / r.std(ddof=1),
        dsr.expected_max_sharpe(float(np.var(trials, ddof=1)), len(trials)),
        len(r),
        float(stats.skew(r)),
        float(stats.kurtosis(r, fisher=False)),
    )
    assert dsr.deflated_sharpe(r, trials) == pytest.approx(want, rel=1e-12)


def test_pbo_hand_examples():
    """Two configurations, four one-observation blocks, all six splits worked by hand."""
    a = np.array([3.0, 1.0, -1.0, -3.0])
    # Anti-persistent: whichever wins in-sample loses out-of-sample (ties count as overfit) -> PBO 1.
    p, logits = pbo.pbo_cscv(np.stack([a, -a], axis=1), n_blocks=4)
    assert p == 1.0 and len(logits) == 6
    # Dominant: B = A + 10 wins every split in and out of sample: rank 2 of 2, w = 2/3, logit ln 2 -> PBO 0.
    p, logits = pbo.pbo_cscv(np.stack([a, a + 10.0], axis=1), n_blocks=4)
    assert p == 0.0
    np.testing.assert_allclose(logits, math.log(2.0))


def test_registry_stores_returns_exactly_and_in_order(tmp_path):
    reg = TrialRegistry(tmp_path / "r.sqlite")
    x = np.array([0.1, -0.2, 1e-300, 1 / 3])
    ids = [reg.log("e", {"i": i}, sharpe=float(i), returns=x * (i + 1), note=f"t{i}") for i in range(3)]
    assert ids == sorted(ids)
    ids2, m = reg.returns_matrix("e")
    assert ids2 == ids and m.shape == (4, 3)
    np.testing.assert_array_equal(m[:, 2], x * 3)  # bit-exact round trip
    assert reg.get(ids[1])["note"] == "t1" and reg.get(ids[1])["config"] == {"i": 1}
    assert reg.returns(ids[0]).tobytes() == x.tobytes()
    assert TrialRegistry(tmp_path / "r.sqlite").n_trials("e") == 3  # persisted
    reg.log("e", {"i": 9}, sharpe=0.0, returns=np.zeros(5))
    with pytest.raises(ValueError, match="different lengths"):
        reg.returns_matrix("e")
    with pytest.raises(KeyError):
        reg.get(10_000)


def test_identifiability_flags_a_flat_direction():
    from ares.models import regime as R
    from ares.validation import identifiability as I

    truth = R.JumpHMMParams([0.0, 0.0], [1.0, 5.0], [0.5, 2.0], [0.0, 0.0], [3.0, 10.0],
                            [[0.99, 0.01], [0.02, 0.98]], [0.5, 0.5])  # fmt: skip
    x, _ = R.simulate(truth, 6000, np.random.default_rng(4))
    ms = R.fit_multistart_sequences([x], n_starts=3, n_states=2, rng=np.random.default_rng(1), max_iter=80)
    rep = I.assess([x], ms, names=("sigma",))
    assert rep.condition == [1.0, 1.0]  # one parameter: perfectly conditioned
    assert all(np.isfinite(se["sigma"]) and se["sigma"] < 0.1 for se in rep.log_se)
    # A jump size with no jumps to measure it is a flat direction of the likelihood.
    flat = ms.best.params.copy(lam=np.array([1e-9, 1e-9]))
    info = I.observed_information([x], flat, 0, names=("sigma", "sigma_j"))
    assert I.condition_number(info) > 1e6
