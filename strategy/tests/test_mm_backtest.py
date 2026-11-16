"""Market-making backtest (M4): events, the C++ simulator through ares_sim_run, and the report.

* events     book diffs rebuild every recorded top-K book exactly; ordering rules
* sanity     the design document's three checks: a zero-fee zero-latency run equals
             the hand-computed PnL; an absurdly wide spread fills nothing while a zero
             spread is run over by informed flow; the PnL split adds up
* properties random streams through the simulator: cash plus inventory is conserved,
             no fill is worse than its limit, nothing fills at its price before the
             queue ahead is consumed, resting fills are always maker, the exposure cap
             holds at every sample
* golden     a fixed day with fixed parameters gives a bit-identical PnL
* speed      a 24-hour day backtests in under 60 seconds
"""

import json
import math
import sys
import time

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ares.__main__ import main
from ares.backtest import mm_backtest as B
from ares.control import avellaneda as AS
from ares.core import engine as E
from ares.core.config import load_config
from ares.core.params import load_params
from ares.core.paths import PARAMS_DIR, REPO_ROOT
from ares.data.synthetic import lcg_day, save_synthetic_day, synthetic_day
from ares.models import regime as R

GOLDEN = REPO_ROOT / "strategy" / "tests" / "golden" / "mm_backtest.json"
HMM = R.JumpHMMParams(
    mu=[0.0, 0.0, 0.0],
    sigma=[1.0, 3.0, 10.0],
    lam=[0.02, 0.2, 2.0],
    mu_j=[0.0, 0.0, -5.0],
    sigma_j=[2.0, 5.0, 15.0],
    A=[[0.9995, 0.0004, 0.0001], [0.002, 0.997, 0.001], [0.004, 0.006, 0.99]],
    pi0=[0.6, 0.3, 0.1],
)


def tight_params(gamma=0.01, tau=5.0, k=(0.2, 0.1, 0.05), q_max=0.01):
    p = load_params(PARAMS_DIR / "example.json")
    p["hmm"].update(sigma=[1.0, 3.0, 10.0], lam=[0.02, 0.2, 2.0], muJ=[0.0, 0.0, -5.0], sigJ=[2.0, 5.0, 15.0])
    p["hmm"].update(mu=[0.0, 0.0, 0.0], A=HMM.A.tolist(), pi0=[0.6, 0.3, 0.1])
    p["fills"] = {"k": list(k), "A": [1.5, 1.0, 0.5]}
    p["quoting"].update(gamma=gamma, tau_s=tau)
    p["risk"].update(q_max=q_max, max_notional=1e9, daily_loss=1e9, max_drawdown=0.99)
    return p


def zero_fee_config(orders_per_min=10_000):
    cfg = load_config()
    cfg["exchange"]["maker_fee_rate"] = 0.0
    cfg["exchange"]["taker_fee_rate"] = 0.0
    cfg["exchange"]["min_notional_usdt"] = 1.0
    cfg["risk"]["max_orders_per_min"] = orders_per_min
    return cfg


def zero_latency_sim(**over):
    sim = B.load_sim_config()
    sim.update(place_latency_ms=0, cancel_latency_ms=0, report_latency_ms=0, decision_interval_ms=0)
    sim.update(exchange_orders_per_10s=100_000)
    sim.update(over)
    return sim


# ---------------------------------------------------------------- events


def test_book_diffs_rebuild_every_recorded_book():
    day = lcg_day("2026-11-10", minutes=3, levels=4, seed=7)
    ts, kind, side, px, qty = B.book_events(day)
    order = np.lexsort((np.arange(len(ts)), ts))
    books = ({}, {})
    rows = iter(range(len(day["book_E_ms"])))
    i = 0
    n = len(ts)
    while i < n:
        t = ts[order[i]]
        j = i
        while j < n and ts[order[j]] == t:
            e = order[j]
            if kind[e] == E.EV_BOOK_CLEAR:
                books[0].clear()
                books[1].clear()
            else:
                b = books[side[e]]
                if qty[e] == 0:
                    b.pop(px[e], None)
                else:
                    b[px[e]] = qty[e]
            j += 1
        r = next(rows)
        while day["book_E_ms"][r] * B.MS != t:  # rows without any change send nothing
            r = next(rows)
        for s, (pk, qk) in enumerate((("book_bid_px", "book_bid_qty"), ("book_ask_px", "book_ask_qty"))):
            want = dict(zip(day[pk][r].tolist(), day[qk][r].tolist(), strict=True))
            assert books[s] == want, (r, s)
        i = j


def test_events_are_ordered_trade_depth_regime_within_a_millisecond():
    day = lcg_day("2026-11-10", minutes=1, levels=2, seed=3)
    ev, t_ms, pi = B.day_events(day, tight_params())
    assert np.all(np.diff(ev.ts_ns) >= 0)
    prio = np.vectorize(B.PRIORITY.get)(ev.kind)
    same = ev.ts_ns[1:] == ev.ts_ns[:-1]
    assert np.all(prio[1:][same] >= prio[:-1][same])
    # Regime vectors: K rows, one per state, summing to 1, every 100 ms of the stretch.
    reg = ev.kind == E.EV_REGIME
    assert reg.sum() == 3 * len(t_ms)
    np.testing.assert_allclose(pi.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.diff(t_ms) == 100)


# ---------------------------------------------------------------- sanity checks


def _flat_day(seconds=10.0, bid=50_000.00, ask=50_000.01):
    """A touch that never moves, with two scripted trades through it.

    The second level's size alternates every row, so the book sends a depth event each
    100 ms (a book silent for 5 s is stale and pulls every quote) while the touch and the
    microprice stay fixed.
    """
    n = int(seconds * 10)
    E_ms = 1_794_268_800_000 + np.arange(n, dtype=np.int64) * 100
    second = np.where(np.arange(n) % 2 == 0, 1.0, 2.0)
    return {
        "book_t_ms": E_ms + 3,
        "book_E_ms": E_ms,
        "book_bid_px": np.tile([bid, bid - 0.01], (n, 1)),
        "book_bid_qty": np.stack([np.ones(n), second], axis=1),
        "book_ask_px": np.tile([ask, ask + 0.01], (n, 1)),
        "book_ask_qty": np.stack([np.ones(n), second], axis=1),
        "book_crossed": np.zeros(n, bool),
        "trade_T_ms": E_ms[[50 % n, 70 % n]] + 50,  # t = 5.05 s and 7.05 s (for days that long)
        "trade_price": np.array([49_000.0, 51_000.0]),
        "trade_qty": np.array([1.0, 1.0]),
        "trade_buyer_maker": np.array([True, False]),  # a seller hits bids, then a buyer lifts asks
        "synced_start_ms": E_ms[:1] + 3,
        "synced_end_ms": E_ms[-1:] + 3,
    }


def test_sanity_zero_fee_zero_latency_matches_hand_computed_pnl(library):
    """Sanity check 1: with no fees and no latency the PnL is exactly what the quotes say."""
    day = _flat_day()
    params = load_params(PARAMS_DIR / "example.json")
    cfg = zero_fee_config()
    # Regime certain calm, every 100 ms: the quotes then follow from the formula alone.
    t_ms = day["book_E_ms"]
    pi = np.tile([1.0, 0.0, 0.0], (len(t_ms), 1))
    ev = B.merge_events(B.book_events(day), B.trade_events(day), B.regime_events(t_ms, pi))
    run = E.sim_run(library, ev, B.offline_config(cfg), params, zero_latency_sim())

    s = (50_000.00 + 50_000.01) / 2  # microprice with equal touch sizes
    q_cfg = AS.QuoteConfig(
        gamma=params["quoting"]["gamma"],
        tau_s=params["quoting"]["tau_s"],
        tick=cfg["exchange"]["tick_usdt"],
        lot=cfg["exchange"]["lot_btc"],
        base_size=cfg["quoting"]["quote_size_btc"],
        q_max=params["risk"]["q_max"],
        maker_fee=0.0,
        pull_threshold=params["quoting"]["pull_liquidation"],
        c_entropy_spread=params["quoting"]["entropy_widen"],
        c_entropy_size=cfg["quoting"]["entropy_shrink"],
    )
    reg = AS.RegimeInputs([1.0, 0.0, 0.0], params["hmm"]["sigma"], params["fills"]["k"])
    first = AS.compute_quotes(AS.MarketInputs(s, 0.0, 0.0, 50_000.00, 50_000.01), reg, q_cfg)
    size = first.bid_size
    after = AS.compute_quotes(AS.MarketInputs(s, size, 0.0, 50_000.00, 50_000.01), reg, q_cfg)
    hand = size * (after.ask - first.bid)  # bought at the first bid, sold at the ask quoted once long

    assert run.result["n_fills"] == 2
    f = run.fills
    assert f["side"].tolist() == [1, -1]
    assert f["px_usdt"][0] == pytest.approx(first.bid, abs=1e-9)
    assert f["px_usdt"][1] == pytest.approx(after.ask, abs=1e-9)
    assert run.result["final_inventory_btc"] == pytest.approx(0.0, abs=1e-15)
    assert run.result["pnl_usdt"] == pytest.approx(hand, abs=1e-9)
    assert hand > 0


def test_sanity_absurdly_wide_spread_fills_nothing(library):
    """Sanity check 2a."""
    day, _ = synthetic_day("2026-11-10", HMM, [0.2, 0.1, 0.05], [1.5, 1.0, 0.5], hours=0.25, levels=3, seed=5)
    res = B.backtest_arrays(day, tight_params(tau=1e7), zero_fee_config(), zero_latency_sim(), library)
    assert res.summary["fills"] == 0
    assert res.split["total_usdt"] == 0.0


def test_sanity_zero_spread_is_run_over_by_informed_flow(library):
    """Sanity check 2b: quoting at the touch against informed takers loses to adverse selection."""
    day, _ = synthetic_day(
        "2026-11-10", HMM, [0.2, 0.1, 0.05], [1.5, 1.0, 0.5], hours=0.5, levels=3, seed=6, informed=0.9
    )
    p = tight_params(gamma=1e-6, tau=1.0, k=(1e6, 1e6, 1e6))  # total spread -> 2/k: one tick each side
    res = B.backtest_arrays(day, p, zero_fee_config(), zero_latency_sim(), library)
    sp = res.split
    assert res.summary["fills"] > 200
    assert sp["adverse_selection_usdt"] > sp["spread_usdt"] > 0  # run over: the flow knew more
    assert res.markouts["horizons"][0]["mean_mid_move_bps"] < 0


def test_sanity_pnl_split_adds_up(library):
    """Sanity check 3: spread - adverse selection - fees + inventory = total, to rounding."""
    day, _ = synthetic_day(
        "2026-11-10", HMM, [0.2, 0.1, 0.05], [1.5, 1.0, 0.5], hours=0.5, levels=3, seed=8, informed=0.3
    )
    cfg = load_config()
    cfg["exchange"]["min_notional_usdt"] = 1.0
    cfg["exchange"]["maker_fee_rate"] = -0.00005  # a rebate: fees are negative and still add up
    cfg["risk"]["max_orders_per_min"] = 600
    res = B.backtest_arrays(day, tight_params(), cfg, None, library)
    sp = res.split
    assert sp["n_fills"] > 50
    parts = math.fsum([sp["spread_usdt"], -sp["adverse_selection_usdt"], -sp["fees_usdt"], sp["inventory_usdt"]])
    assert parts == pytest.approx(sp["total_usdt"], abs=1e-12)
    assert abs(sp["residual_usdt"]) < 1e-9
    assert sp["total_usdt"] == pytest.approx(res.summary["pnl_usdt"], abs=1e-9)
    assert sp["fees_usdt"] < 0


# ---------------------------------------------------------------- properties


@st.composite
def market(draw):
    n = draw(st.integers(80, 400))
    levels = draw(st.integers(1, 3))
    seed = draw(st.integers(0, 2**32 - 1))
    rng = np.random.default_rng(seed)
    b = 5_000_000 + np.cumsum(rng.integers(-2, 3, n))
    E_ms = 1_794_268_800_000 + np.arange(n, dtype=np.int64) * 100
    j = np.arange(levels)
    bid_px = np.round((b[:, None] - j) * 0.01, 2)
    ask_px = np.round((b[:, None] + 1 + j) * 0.01, 2)
    bq = np.round(rng.uniform(0.0001, 0.01, (n, levels)), 5)
    aq = np.round(rng.uniform(0.0001, 0.01, (n, levels)), 5)
    m = rng.poisson(draw(st.floats(0.2, 3.0)), n)
    rows = np.repeat(np.arange(n), m)
    buy = rng.random(len(rows)) < 0.5
    reach = rng.integers(0, 40, len(rows))
    T = E_ms[rows] + 1 + rng.integers(0, 98, len(rows))
    order = np.argsort(T, kind="stable")
    px = np.where(buy, b[rows] + 1 + reach, b[rows] - reach) * 0.01
    day = {
        "book_t_ms": E_ms + 3,
        "book_E_ms": E_ms,
        "book_bid_px": bid_px,
        "book_bid_qty": bq,
        "book_ask_px": ask_px,
        "book_ask_qty": aq,
        "book_crossed": np.zeros(n, bool),
        "trade_T_ms": T[order],
        "trade_price": np.round(px[order], 2),
        "trade_qty": np.round(rng.uniform(0.00001, 0.003, len(rows)), 5)[order],
        "trade_buyer_maker": ~buy[order],
        "synced_start_ms": E_ms[:1] + 3,
        "synced_end_ms": E_ms[-1:] + 3,
    }
    sim = zero_latency_sim(
        place_latency_ms=draw(st.sampled_from([0, 30, 150])),
        cancel_latency_ms=draw(st.sampled_from([0, 30, 400])),
        report_latency_ms=draw(st.sampled_from([0, 50])),
        decision_interval_ms=draw(st.sampled_from([0, 100, 250])),
        exchange_orders_per_10s=draw(st.sampled_from([5, 50, 100_000])),
        equity_sample_ms=100,
    )
    fee = draw(st.sampled_from([0.0, 0.0002, -0.0001]))
    q_max = draw(st.sampled_from([0.0002, 0.0005, 0.01]))
    return day, sim, fee, q_max


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(market())
def test_simulator_invariants_on_random_streams(library, case):
    day, sim, fee, q_max = case
    cfg = zero_fee_config()
    cfg["exchange"]["maker_fee_rate"] = fee
    cfg["exchange"]["taker_fee_rate"] = abs(fee)
    cfg["quoting"]["quote_size_btc"] = 0.0002
    p = tight_params(gamma=0.01, tau=0.5, k=(5.0, 5.0, 5.0), q_max=q_max)
    res = B.backtest_arrays(day, p, cfg, sim, library)
    f, r = res.run.fills, res.run.result
    start = float(cfg["account"]["start_cash_usdt"])
    s = f["side"].astype(float)
    # Cash plus inventory is conserved: every fill moves cash by exactly -s q p - fee.
    assert r["final_cash_usdt"] == pytest.approx(
        start - math.fsum(s * f["qty_btc"] * f["px_usdt"]) - math.fsum(f["fee_usdt"]), abs=1e-9
    )
    assert r["final_inventory_btc"] == pytest.approx(math.fsum(s * f["qty_btc"]), abs=1e-12)
    maker = f["liquidity"] == E.MAKER
    # No fill worse than its limit; at-price fills exactly at it.
    buy, sell = maker & (f["side"] > 0), maker & (f["side"] < 0)
    assert np.all(f["px_usdt"][buy] <= f["limit_px_usdt"][buy] + 1e-9)
    assert np.all(f["px_usdt"][sell] >= f["limit_px_usdt"][sell] - 1e-9)
    at_price = f["cause"] == E.FILL_AT_PRICE
    np.testing.assert_allclose(f["px_usdt"][at_price], f["limit_px_usdt"][at_price])
    # Nothing fills at its price while volume is still ahead of it.
    assert np.all(f["queue_ahead_btc"][at_price] == 0.0)
    # Resting orders only ever fill as maker (post-only); taker fills come only from market orders.
    assert np.all(f["cause"][~maker] == E.FILL_MARKET)
    assert np.all(f["cause"][maker] != E.FILL_MARKET)
    np.testing.assert_allclose(f["fee_usdt"][maker], fee * f["px_usdt"][maker] * f["qty_btc"][maker], atol=1e-15)
    # The exposure cap: inventory never beyond q_max, whatever the latency.
    if len(res.run.equity):
        assert np.all(np.abs(res.run.equity["inventory_btc"]) <= q_max + 1e-12)
    assert r["max_abs_inventory_btc"] <= q_max + 1e-12
    # The split adds up on every stream.
    assert abs(res.split["residual_usdt"]) < 1e-9


def test_queue_position_delays_fills_until_the_queue_is_consumed(library):
    """A quote joining 0.5 BTC at its price fills only after 0.5 BTC has traded there."""
    # A two-tick spread, 50 000.01 x 0.5 bid against 50 000.03 x 0.4: the microprice is about
    # 50 000.021, and with a near-zero formula spread the bid is one tick below it, at the touch.
    day = _flat_day(seconds=6.0, bid=50_000.01, ask=50_000.03)
    day["book_bid_qty"][:, 0] = 0.5
    day["book_ask_qty"][:, 0] = 0.4
    params = load_params(PARAMS_DIR / "example.json")
    cfg = zero_fee_config()
    t_ms = day["book_E_ms"]
    pi = np.tile([1.0, 0.0, 0.0], (len(t_ms), 1))
    params["quoting"]["tau_s"] = 1e-9
    params["fills"]["k"] = [1e9, 1e9, 1e9]
    T = t_ms[30] + 50
    day.update(
        trade_T_ms=np.array([T, T + 100, T + 200]),
        trade_price=np.array([50_000.01, 50_000.01, 50_000.01]),
        trade_qty=np.array([0.3, 0.19995, 0.001]),
        trade_buyer_maker=np.array([True, True, True]),
    )
    ev = B.merge_events(B.book_events(day), B.trade_events(day), B.regime_events(t_ms, pi))
    run = E.sim_run(library, ev, B.offline_config(cfg), params, zero_latency_sim())
    bids = run.fills[run.fills["side"] > 0]
    assert len(bids) == 1
    assert bids["ts_ns"][0] == (T + 200) * B.MS  # not before the third trade
    # The second trade left 0.00005 ahead; the third consumed it and filled the rest of the size.
    assert bids["qty_btc"][0] == pytest.approx(0.0001, abs=1e-12)
    assert bids["cause"][0] == E.FILL_AT_PRICE and bids["queue_ahead_btc"][0] == 0.0


# ---------------------------------------------------------------- golden replay


def golden_params():
    """Volatilities on the scale of the integer day (about 0.004 bps per sqrt s): quotes a few ticks out."""
    p = tight_params(gamma=0.01, tau=5.0, k=(5.0, 3.0, 2.0))
    p["hmm"].update(sigma=[0.005, 0.02, 0.1], sigJ=[0.01, 0.05, 0.2], muJ=[0.0, 0.0, 0.0])
    return p


def _golden_run(library):
    day = lcg_day("2026-11-10", minutes=30, levels=3, seed=20261110)
    sim = B.load_sim_config()
    sim.update(place_latency_ms=50, cancel_latency_ms=80, report_latency_ms=20)
    cfg = zero_fee_config(orders_per_min=600)
    cfg["exchange"]["maker_fee_rate"] = -0.00002  # a small rebate: fees are exercised, the fee floor never binds
    return B.backtest_arrays(day, golden_params(), cfg, sim, library)


def test_golden_replay_is_bit_identical(library):
    a, b = _golden_run(library), _golden_run(library)
    assert a.run.result["n_fills"] > 20
    assert a.run.result["pnl_usdt"].hex() == b.run.result["pnl_usdt"].hex()
    assert a.run.fills.tobytes() == b.run.fills.tobytes()
    gold = json.loads(GOLDEN.read_text(encoding="utf-8"))
    entry = gold.get(sys.platform)
    if entry is None:
        pytest.skip(f"no golden values for {sys.platform}; run tools/make_golden.py on this platform")
    assert a.run.result["n_fills"] == entry["n_fills"]
    assert a.run.result["n_orders"] == entry["n_orders"]
    assert a.run.result["pnl_usdt"].hex() == entry["pnl_hex"], (a.run.result["pnl_usdt"], entry["pnl"])


# ---------------------------------------------------------------- speed and the command line


@pytest.mark.slow
def test_one_day_backtest_runs_in_under_a_minute(library):
    day, _ = synthetic_day("2026-11-10", HMM, [0.2, 0.1, 0.05], [1.5, 1.0, 0.5], hours=24, levels=10, seed=9)
    cfg = zero_fee_config(orders_per_min=600)
    t = time.perf_counter()
    res = B.backtest_arrays(day, tight_params(), cfg, None, library)
    elapsed = time.perf_counter() - t
    assert res.summary["hours"] > 23.9
    assert elapsed < 60.0, res.timings
    assert abs(res.split["residual_usdt"]) < 1e-8


def test_backtest_command_writes_a_report(library, tmp_path):
    day, _ = synthetic_day("2026-11-10", HMM, [0.2, 0.1, 0.05], [1.5, 1.0, 0.5], hours=0.2, levels=3, seed=10)
    save_synthetic_day(tmp_path / "clean" / "2026-11-10.npz", day)
    (tmp_path / "p.json").write_text(json.dumps(tight_params()), encoding="utf-8")
    code = main(
        ["backtest", "--day", "2026-11-10", "--clean-dir", str(tmp_path / "clean"), "--params", str(tmp_path / "p.json"),
         "--report-dir", str(tmp_path / "out")]
    )  # fmt: skip
    assert code == 0
    md = (tmp_path / "out" / "2026-11-10_2026-12-04_v1.md").read_text(encoding="utf-8")
    assert "PnL split" in md and "Markouts" in md
    assert main(["backtest", "--day", "2026-01-01", "--clean-dir", str(tmp_path / "clean")]) == 1
