"""Drift detectors (adaptive/drift_detection.py): CUSUM run lengths and release, exact W1,
quantile-sketch W1, the shift monitor's persistence, PIT uniformity, binomial tails."""

import numpy as np
import pytest
from scipy import stats

from ares.adaptive import drift_detection as D


def test_cusum_alarms_on_a_shift_and_releases():
    c = D.Cusum(nu=0.5, h=5.0)
    rng = np.random.default_rng(0)
    hits = [c.update(e) for e in rng.normal(2.0, 1, 50)]
    assert any(hits) and hits.index(True) < 10  # mean shift of 2 sd: detected within a few steps
    for _ in range(100):
        c.update(-1.0)
    assert not c.alarm and c.n_alarms == 1  # released, one alarm per excursion
    c.update(100.0)
    c.reset()
    assert c.s == 0.0 and not c.alarm
    with pytest.raises(ValueError):
        D.Cusum(nu=0.1, h=0.0)


def test_cusum_false_alarm_rate_matches_the_run_length_theory():
    """In control, alarms come about once per ARL0 steps; Siegmund's approximation for unit
    variance: ARL0 = (exp(2 k b) - 2 k b - 1) / (2 k^2), b = h + 1.166."""
    rng = np.random.default_rng(1)
    k, h, n = 0.5, 8.0, 100_000
    c = D.Cusum(nu=k, h=h)
    alarms = 0
    for e in rng.normal(0, 1, n):
        if c.update(e):  # the textbook run length: restart from zero after each alarm
            alarms += 1
            c.reset()
    b = h + 1.166
    arl0 = (np.exp(2 * k * b) - 2 * k * b - 1) / (2 * k * k)
    assert 0 < alarms <= 3 * n / arl0 + 3


def test_wasserstein_exact_and_from_quantiles():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 5000), rng.normal(0.5, 1, 7000)
    assert D.wasserstein1(a, b) == pytest.approx(stats.wasserstein_distance(a, b), rel=1e-12)
    assert D.wasserstein1(a, a) == 0.0
    # A shift by c moves W1 by c; the quantile sketch sees the same.
    assert D.wasserstein1(a, a + 0.3) == pytest.approx(0.3, rel=1e-9)
    qa, qb = D.quantile_sketch(a), D.quantile_sketch(a + 0.3)
    assert D.w1_quantiles(qa, qb) == pytest.approx(0.3, rel=1e-9)
    with pytest.raises(ValueError):
        D.wasserstein1([], [1.0])
    with pytest.raises(ValueError):
        D.w1_quantiles([1.0], [1.0, 2.0])


def test_threshold_and_shift_monitor():
    rng = np.random.default_rng(3)
    ref = rng.normal(0, 1, 60_000)
    thr = D.w1_threshold(ref, 2000, quantile=0.99, n_draws=200, seed=1)
    assert 0 < thr < 0.2
    m = D.ShiftMonitor(D.quantile_sketch(ref), window=2000, every=500, threshold=thr, persist=2)
    assert not any(m.update(x) for x in rng.normal(0, 1, 10_000))  # in control: quiet (persist 2)
    shifted = [m.update(x) for x in rng.normal(0, 2.0, 6000)]
    assert any(shifted)
    first = shifted.index(True)
    assert first >= 500  # needs two checks over the threshold
    for x in rng.normal(0, 1, 4000):
        m.update(x)
    assert not m.alarm  # clears once the window is back in control
    with pytest.raises(ValueError):
        D.ShiftMonitor([0.0] * 3, 10, 1, 1.0)


def test_ring_is_bounded():
    r = D._Ring(5)
    for i in range(23):
        r.push(float(i))
    assert r.full and sorted(r.values().tolist()) == [18.0, 19.0, 20.0, 21.0, 22.0]
    assert len(r.buf) == 5


def test_pit_and_binomial():
    rng = np.random.default_rng(4)
    assert D.ks_uniform_pvalue(rng.random(5000)) > 0.001
    assert D.ks_uniform_pvalue(rng.random(5000) ** 2) < 1e-6
    assert D.ks_uniform_pvalue([]) == 1.0
    assert D.binomial_tail_pvalue(0, 100, 0.01) == 1.0
    assert D.binomial_tail_pvalue(10, 100, 0.01) < 1e-4
    assert D.binomial_tail_pvalue(1, 100, 0.01) == pytest.approx(1 - 0.99**100)
