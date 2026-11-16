"""Fill intensity lambda(delta) = A exp(-k delta) per regime (models/fills.py)."""

import numpy as np
import pytest

from ares.models import fills as F


def test_recovers_k_and_A_from_exponential_reaches():
    rng = np.random.default_rng(1)
    for k, A in [(2.0, 1.5), (0.4, 0.5), (8.0, 3.0)]:
        _, reach = F.simulate_reaches(k, A, seconds=20_000, rng=rng)
        fit = F.fit_intensity(reach, exposure_s=20_000)
        assert fit.method == "wls"
        assert fit.k == pytest.approx(k, rel=0.05)
        assert pytest.approx(A, rel=0.05) == fit.A
        assert fit.r2 > 0.99
        # The maximum-likelihood check agrees with the curve when the shape is right.
        assert fit.k_mle == pytest.approx(k, rel=0.05) and fit.A_mle == pytest.approx(A, rel=0.03)


def test_survival_counts_are_exact():
    grid, counts = F.survival_rates(np.array([0.0, 0.5, 0.5, 2.0]), np.ones(4), 1.0, bucket=0.5, max_delta=2.0)
    np.testing.assert_allclose(grid, [0.0, 0.5, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(counts, [4, 3, 1, 1, 1])


def test_regime_weights_separate_two_populations():
    """Two regimes with different curves, mixed in time: weighting by pi recovers each one."""
    rng = np.random.default_rng(2)
    t0, r0 = F.simulate_reaches(2.0, 1.5, 30_000, rng)
    t1, r1 = F.simulate_reaches(0.5, 0.6, 10_000, rng)
    reach = np.concatenate([r0, r1])
    probs = np.zeros((len(reach), 2))
    probs[: len(r0), 0] = 1.0
    probs[len(r0) :, 1] = 1.0
    fits = F.fit_by_regime(reach, probs, np.array([30_000.0, 10_000.0]))
    assert fits[0].k == pytest.approx(2.0, rel=0.06) and pytest.approx(1.5, rel=0.06) == fits[0].A
    assert fits[1].k == pytest.approx(0.5, rel=0.08) and pytest.approx(0.6, rel=0.08) == fits[1].A
    del t0, t1


def test_soft_weights_and_units():
    """Splitting every order 50/50 between two regimes of equal exposure leaves the curve unchanged."""
    rng = np.random.default_rng(3)
    _, reach = F.simulate_reaches(1.0, 1.0, 20_000, rng)
    probs = np.full((len(reach), 2), 0.5)
    a, b = F.fit_by_regime(reach, probs, np.array([10_000.0, 10_000.0]))
    whole = F.fit_intensity(reach, 20_000)
    assert a.k == pytest.approx(whole.k, rel=1e-9) and pytest.approx(whole.A, rel=1e-9) == a.A
    assert b.k == pytest.approx(a.k, rel=1e-12)


def test_few_orders_fall_back_to_maximum_likelihood():
    fit = F.fit_intensity(np.array([0.1, 0.3, 0.2]), exposure_s=100.0)
    assert fit.method == "mle"
    assert fit.k == pytest.approx(1 / 0.2) and pytest.approx(3 / 200) == fit.A


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        F.fit_intensity(np.array([0.1]), exposure_s=0.0)
    with pytest.raises(ValueError):
        F.fit_intensity(np.zeros(0), exposure_s=10.0)


def test_k_is_always_positive_for_the_parameter_file():
    """A flat curve (every order at the touch) must not produce k <= 0."""
    fit = F.fit_intensity(np.zeros(1000), exposure_s=100.0)
    assert fit.k > 0 and fit.A > 0
