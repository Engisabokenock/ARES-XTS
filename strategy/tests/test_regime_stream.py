"""The causal regime stream (live/regime_stream.py): step-wise (live) and vectorized (backtest)
forms agree exactly, the C++ filter step agrees with the Python reference filter, and the
stretch rules hold (start, stationary first point, staleness, resync, invalid books)."""

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from test_mm_backtest import tight_params

from ares.adaptive.model_health import make_filter
from ares.live import regime_stream as S
from ares.models import regime as R

# Small monitor windows so health rows appear within a test-sized day.
SMALL_HEALTH = {
    "health": {
        "pit_window": 200,
        "pit_every": 50,
        "w1_window": 200,
        "w1_every": 50,
        "w1_persist": 1,
        "w1_quantile": 0.99,
        "threshold_draws": 100,
        "reference_steps": 20000,
        "cusum_h_sd": 8.0,
    }
}


def random_day(seed: int, n: int = 3000):
    """Market messages: (ts_ms, is_book, replace, top) with gaps, crossed and one-sided books, resyncs."""
    rng = np.random.default_rng(seed)
    ts = 1_793_577_600_000 + np.cumsum(rng.integers(1, 250, n))
    gaps = rng.random(n) < 0.004
    ts = ts + np.cumsum(np.where(gaps, rng.integers(5_000, 20_000, n), 0))
    is_book = rng.random(n) < 0.7
    replace = is_book & (rng.random(n) < 0.01)
    mid = 67_000 + np.cumsum(rng.normal(0, 0.8, n)) + np.where(rng.random(n) < 0.002, rng.normal(0, 30, n), 0)
    half = rng.integers(1, 4, n) * 0.005
    bp, ap = np.round(mid - half, 2), np.round(mid + half, 2)
    bq, aq = rng.uniform(0.01, 2.0, n), rng.uniform(0.01, 2.0, n)
    crossed = rng.random(n) < 0.003
    bp = np.where(crossed, ap + 0.01, bp)
    one_sided = rng.random(n) < 0.003
    aq = np.where(one_sided, 0.0, aq)
    top = np.stack([bp, bq, ap, aq], axis=1)
    return ts.astype(np.int64), is_book, replace, top


def live_rows(params, lib, config, ts, is_book, replace, top):
    s = S.RegimeStream(params, lib, config)
    t_out, pi_out, ht, hl, st_out = [], [], [], [], []
    for i in range(len(ts)):
        for u in s.advance(int(ts[i])):
            t_out.append(u.t_ms)
            pi_out.append(u.pi)
            st_out.append(u.stats if u.stats is not None else (np.nan,) * 4)
            if u.health is not None:
                ht.append(u.t_ms)
                hl.append(u.health)
        if is_book[i]:
            s.on_book(int(ts[i]), tuple(top[i]), bool(replace[i]))
    return np.array(t_out, np.int64), np.array(pi_out), np.array(ht, np.int64), np.array(hl), np.array(st_out)


@settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 2**31 - 1))
def test_step_wise_and_vectorized_streams_agree_exactly(library, seed):
    params = tight_params()
    ts, is_book, replace, top = random_day(seed)
    t, pi, ht, hl, stats = live_rows(params, library, SMALL_HEALTH, ts, is_book, replace, top)
    rows = S.stream_rows(ts[is_book], replace[is_book], top[is_book], int(ts[-1]), params, library, SMALL_HEALTH)
    assert len(t) > 100
    assert np.array_equal(t, rows.t_ms)
    assert pi.tobytes() == rows.pi.tobytes()  # bit for bit
    assert np.array_equal(np.isnan(stats), np.isnan(rows.stats))
    assert np.array_equal(np.nan_to_num(stats), np.nan_to_num(rows.stats))
    assert np.array_equal(ht, rows.health_t_ms) and np.array_equal(hl, rows.health_level)


def test_health_rows_appear_and_agree_on_a_shifted_market(library):
    """A day whose volatility is far from the model's: the monitors alarm in both forms alike."""
    params = tight_params()
    ts, is_book, replace, top = random_day(5, n=6000)
    top = top.copy()
    top[:, [0, 2]] += np.cumsum(np.random.default_rng(1).normal(0, 6.0, len(ts)))[:, None]  # far more volatile
    t, _, ht, hl, _ = live_rows(params, library, SMALL_HEALTH, ts, is_book, replace, top)
    rows = S.stream_rows(ts[is_book], replace[is_book], top[is_book], int(ts[-1]), params, library, SMALL_HEALTH)
    assert len(ht) >= 1 and max(hl) >= 2  # red at least once
    assert np.array_equal(ht, rows.health_t_ms) and np.array_equal(hl, rows.health_level)
    assert np.array_equal(t, rows.t_ms)


def test_cpp_filter_step_matches_the_python_reference_filter(library):
    p = S.hmm_from_params(tight_params())
    stat = p.stationary()
    x, _ = R.simulate(p.copy(pi0=stat), 3000, np.random.default_rng(2))
    f = make_filter(p, library)
    f.reset(stat)
    ref = R.OnlineRegimeFilter(p.copy(pi0=stat))
    m = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(x)]) * 1e-4)
    worst = 0.0
    for i in range(len(x)):
        lp_ref = ref.predictive_logpdf(float(1e4 * np.log(m[i + 1] / m[i])))
        out = f.step(m[i], m[i + 1])
        assert out is not None
        pi, stats = out
        pr = ref.step(float(1e4 * np.log(m[i + 1] / m[i])))
        worst = max(worst, float(np.max(np.abs(pi - pr))))
        assert stats[1] == pytest.approx(lp_ref, abs=1e-9)
        assert 0.0 <= stats[2] <= 1.0
    assert worst < 1e-10


def test_stretch_rules(library):
    params = tight_params()
    s = S.RegimeStream(params, library)
    stat = s.stationary
    top = (66999.99, 1.0, 67000.01, 1.0)
    assert s.advance(1_000) == []  # nothing before a book
    s.on_book(1_050, top, True)
    out = s.advance(1_250)  # due: 1100, 1200 (the first carries the stationary law)
    assert [u.t_ms for u in out] == [1100, 1200]
    assert np.array_equal(out[0].pi, stat) and out[0].stats is None and out[1].stats is not None
    # Nothing at or after the newest message's time.
    assert [u.t_ms for u in s.advance(1_300)] == []
    # Stale: no book for more than 5 s ends the stretch at the first grid point past it.
    out = s.advance(9_000)
    assert out[-1].t_ms == 6_000  # 6000 - 1050 <= 5000 < 6100 - 1050
    assert s.advance(20_000) == []
    # A valid book restarts at the next grid point with the stationary law.
    s.on_book(20_010, top, False)
    out = s.advance(20_150)
    assert [u.t_ms for u in out] == [20_100] and np.array_equal(out[0].pi, stat)
    # A crossed book ends the stretch; the next valid one starts a new stretch.
    s.on_book(20_160, (67000.02, 1.0, 67000.01, 1.0), False)
    assert s.advance(20_500) == []
    s.on_book(20_510, top, False)
    out = s.advance(20_700)
    assert [u.t_ms for u in out] == [20_600] and out[0].stats is None
    # A snapshot (resync) restarts too, and a disconnect ends it.
    s.on_book(20_750, top, True)
    out = s.advance(20_850)
    assert [u.t_ms for u in out] == [20_800] and out[0].stats is None
    s.on_disconnect()
    assert s.advance(30_000) == []


def test_microprice_and_validity():
    assert S.microprice(100.0, 1.0, 102.0, 3.0) == pytest.approx((100 * 3 + 102 * 1) / 4)
    assert S.valid_top(1.0, 1.0, 2.0, 1.0)
    assert not S.valid_top(2.0, 1.0, 2.0, 1.0)  # locked
    assert not S.valid_top(1.0, 0.0, 2.0, 1.0)  # one-sided
    assert not S.valid_top(float("nan"), 1.0, 2.0, 1.0)
