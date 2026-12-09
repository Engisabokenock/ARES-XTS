"""Each adversarial scenario produces exactly its intended perturbation (simulation/scenarios.py)."""

import numpy as np
import pytest

from ares.data.synthetic import lcg_day
from ares.simulation import scenarios as S

BOOK = ("book_bid_px", "book_bid_qty", "book_ask_px", "book_ask_qty")
TRADES = ("trade_T_ms", "trade_price", "trade_qty", "trade_buyer_maker")


@pytest.fixture(scope="module")
def day():
    return lcg_day("2026-11-10", minutes=20, levels=5, seed=11)


def _in(day, w):
    return (day["book_E_ms"] >= w[0]) & (day["book_E_ms"] < w[1])


def _tin(day, w):
    return (day["trade_T_ms"] >= w[0]) & (day["trade_T_ms"] < w[1])


def ticks(px):
    return np.round(px / 0.01)


def test_liquidity_disappears_scales_one_side_inside_the_window(day):
    s = S.liquidity_disappears(day, np.random.default_rng(1), side="ask", frac=0.7, duration_s=30)
    m = _in(day, s.window)
    assert 290 <= m.sum() <= 300
    np.testing.assert_allclose(s.day["book_ask_qty"][m], day["book_ask_qty"][m] * 0.3)
    np.testing.assert_array_equal(s.day["book_ask_qty"][~m], day["book_ask_qty"][~m])
    for k in ("book_bid_px", "book_bid_qty", "book_ask_px", *TRADES):
        np.testing.assert_array_equal(s.day[k], day[k])


def test_random_draws_stay_in_their_ranges(day):
    for seed in range(20):
        rng = np.random.default_rng(seed)
        s = S.liquidity_disappears(day, rng)
        assert 0.5 <= s.settings["frac"] <= 0.9 and 5 <= s.settings["duration_s"] <= 60
        assert 10 <= S.spread_explodes(day, rng).settings["mult"] <= 50
        assert 3 <= S.volatility_explosion(day, rng).settings["scale"] <= 10
        assert 0.85 <= S.jump_cascade(day, rng).settings["rho"] <= 0.98
        assert 500 <= S.cancellation_race(day, rng).sim_overrides["cancel_latency_ms"] <= 3000
        w = S.exchange_disconnect(day, rng).window
        assert day["book_E_ms"][0] <= w[0] < w[1] <= day["book_E_ms"][-1]


def test_spread_explodes_widens_the_touch_by_whole_ticks(day):
    s = S.spread_explodes(day, np.random.default_rng(2), mult=20, duration_s=20)
    m = _in(day, s.window)
    old = ticks(day["book_ask_px"][:, 0]) - ticks(day["book_bid_px"][:, 0])
    new = ticks(s.day["book_ask_px"][:, 0]) - ticks(s.day["book_bid_px"][:, 0])
    np.testing.assert_array_equal(new[m], old[m] + np.round(old[m] * 19))
    np.testing.assert_array_equal(new[~m], old[~m])
    # Every level of a side moves by the same number of ticks; quantities untouched.
    db = ticks(day["book_bid_px"]) - ticks(s.day["book_bid_px"])
    assert np.all(db == db[:, :1]) and np.all(db[m, 0] >= 0)
    np.testing.assert_array_equal(s.day["book_bid_qty"], day["book_bid_qty"])
    # Trades move with their side: buys up, sells down, none outside the window.
    t = _tin(day, s.window)
    move = ticks(s.day["trade_price"]) - ticks(day["trade_price"])
    assert np.all(move[~t] == 0)
    buy = ~day["trade_buyer_maker"].astype(bool)
    assert np.all(move[t & buy] >= 0) and np.all(move[t & ~buy] <= 0)


def test_volatility_explosion_scales_moves_and_then_holds_the_shift(day):
    s = S.volatility_explosion(day, np.random.default_rng(3), scale=5.0, duration_s=120)
    m = _in(day, s.window)
    mid0 = 0.5 * (day["book_bid_px"][:, 0] + day["book_ask_px"][:, 0])
    mid1 = 0.5 * (s.day["book_bid_px"][:, 0] + s.day["book_ask_px"][:, 0])
    base = mid0[np.flatnonzero(m)[0]]
    np.testing.assert_allclose(mid1[m] - base, 5.0 * (mid0[m] - base), atol=0.005 + 1e-9)  # within half a tick
    before = day["book_E_ms"] < s.window[0]
    after = day["book_E_ms"] >= s.window[1]
    np.testing.assert_array_equal(s.day["book_bid_px"][before], day["book_bid_px"][before])
    shift = ticks(s.day["book_bid_px"][after]) - ticks(day["book_bid_px"][after])
    assert np.all(shift == shift[0, 0])  # one constant shift afterwards
    np.testing.assert_array_equal(s.day["book_bid_qty"], day["book_bid_qty"])


def test_jump_cascade_adds_only_sells_in_the_window_with_permanent_impact(day):
    s = S.jump_cascade(day, np.random.default_rng(4), rho=0.95, duration_s=60, impact_ticks=3)
    n = s.settings["n_sells"]
    assert n > 0
    added = s.day["trade_agg_id"] < 0
    assert added.sum() == n
    assert np.all(s.day["trade_buyer_maker"][added])  # sells
    assert np.all((s.day["trade_T_ms"][added] >= s.window[0]) & (s.day["trade_T_ms"][added] < s.window[1]))
    before = day["book_E_ms"] < s.window[0]
    after = day["book_E_ms"] >= s.window[1]
    np.testing.assert_array_equal(s.day["book_bid_px"][before], day["book_bid_px"][before])
    np.testing.assert_array_equal(ticks(day["book_bid_px"][after]) - ticks(s.day["book_bid_px"][after]), 3 * n)
    assert len(s.day["trade_T_ms"]) == len(day["trade_T_ms"]) + n
    assert np.all(np.diff(s.day["trade_T_ms"]) >= 0)


def test_spoof_wall_appears_only_far_from_the_price_and_is_never_traded(day):
    s = S.spoof_walls(day, np.random.default_rng(5), side="bid", size_btc=25.0, distance_ticks=3, duration_s=60)
    dq = s.day["book_bid_qty"] - day["book_bid_qty"]
    rows = np.flatnonzero(np.abs(dq).sum(axis=1) > 0)
    assert len(rows) == s.settings["rows_with_wall"] > 0
    assert np.all(_in(day, s.window)[rows])
    for r in rows:
        j = np.flatnonzero(dq[r])
        assert len(j) == 1 and dq[r, j[0]] == pytest.approx(25.0)
        assert ticks(day["book_bid_px"][r, 0]) - ticks(day["book_bid_px"][r, j[0]]) >= 2
    for k in ("book_bid_px", "book_ask_px", "book_ask_qty", *TRADES):
        np.testing.assert_array_equal(s.day[k], day[k])


def test_cancellation_race_changes_only_the_simulator(day):
    s = S.cancellation_race(day, np.random.default_rng(6), delay_ms=1500)
    assert s.sim_overrides == {"cancel_latency_ms": 1500}
    for k in day:
        np.testing.assert_array_equal(s.day[k], day[k])


def test_exchange_disconnect_removes_the_window_and_splits_sync(day):
    s = S.exchange_disconnect(day, np.random.default_rng(7), duration_s=40)
    w = s.window
    assert not _in(s.day, w).any() and not _tin(s.day, w).any()
    keep = ~_in(day, w)
    for k in BOOK:
        np.testing.assert_array_equal(s.day[k], day[k][keep])
    np.testing.assert_array_equal(s.day["trade_T_ms"], day["trade_T_ms"][~_tin(day, w)])
    assert len(s.day["synced_start_ms"]) == 2
    assert s.day["synced_end_ms"][0] == w[0] + 3 and s.day["synced_start_ms"][1] == w[1] + 3


def test_correlated_shock_combines_three_in_one_window(day):
    s = S.correlated_shock(day, np.random.default_rng(8), duration_s=90)
    m = _in(day, s.window)
    assert s.settings["liquidity"]["side"] == "bid"
    ratio = s.day["book_bid_qty"][m] / day["book_bid_qty"][m]
    np.testing.assert_allclose(ratio, 1 - s.settings["liquidity"]["frac"])
    assert (s.day["trade_agg_id"] < 0).sum() == s.settings["cascade"]["n_sells"]
    np.testing.assert_array_equal(s.day["book_ask_qty"], day["book_ask_qty"])


def test_all_scenarios_are_reproducible(day):
    a, b = S.all_scenarios(day, seed=3), S.all_scenarios(day, seed=3)
    assert [s.name for s in a] == list(S.NAMES)
    for x, y in zip(a, b, strict=True):
        assert x.window == y.window and x.settings == y.settings
        for k in x.day:
            np.testing.assert_array_equal(x.day[k], y.day[k])
