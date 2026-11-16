"""From daily files to model inputs (data/observations.py), on synthetic days with known truth."""

import numpy as np
import pytest

from ares.data import observations as O
from ares.data.synthetic import save_synthetic_day, synthetic_day
from ares.models import regime as R

HMM = R.JumpHMMParams(
    mu=[0.0, 0.0],
    sigma=[1.0, 6.0],
    lam=[0.02, 1.0],
    mu_j=[0.0, -3.0],
    sigma_j=[2.0, 10.0],
    A=[[0.999, 0.001], [0.005, 0.995]],
    pi0=[0.8, 0.2],
)


@pytest.fixture(scope="module")
def day(tmp_path_factory):
    arrays, truth = synthetic_day(
        "2026-11-10", HMM, [2.0, 0.5], [1.0, 0.5], hours=0.5, levels=3, seed=4, gaps=[(600, 620)]
    )
    path = save_synthetic_day(tmp_path_factory.mktemp("clean") / "2026-11-10.npz", arrays)
    return path, arrays, truth


def test_returns_match_the_generating_path_and_skip_the_gap(day):
    path, arrays, truth = day
    obs = O.load_day_obs(path)
    assert len(obs.segments) == 2  # one gap: two stretches, never joined
    x = np.concatenate(obs.sequences)
    # Every return equals the simulated one at its step (the microprice reproduces the price path).
    t0 = int(arrays["book_E_ms"][0])
    steps = np.concatenate([(s.t_ms[1:] - t0) // O.DT_MS for s in obs.segments])
    np.testing.assert_allclose(x, truth.x_bps[steps], atol=2e-3)
    gap_lo, gap_hi = t0 + 600_000, t0 + 620_000
    for s in obs.segments:
        assert not ((s.t_ms > gap_lo) & (s.t_ms < gap_hi)).any()
    assert obs.segments[0].t_ms[-1] < gap_lo and obs.segments[1].t_ms[0] >= gap_hi


def test_grid_is_100ms_in_exchange_time(day):
    path, _, _ = day
    for s in O.load_day_obs(path).segments:
        assert np.all(np.diff(s.t_ms) == O.DT_MS) and s.t_ms[0] % O.DT_MS == 0
        assert len(s.t_ms) == len(s.x_bps) + 1


def test_sweeps_measure_reach_from_the_mid_before(day):
    path, arrays, _ = day
    sw = O.load_day_obs(path).sweeps
    # One trade per order in the synthetic day, except two on one side in the same millisecond (one order).
    n_trades = len(arrays["trade_T_ms"])
    assert 0.998 * n_trades <= len(sw.t_ms) <= n_trades
    assert np.all(sw.reach_usdt >= 0)
    # Buys print at or above the ask: reach at least half the spread.
    assert np.all(sw.reach_usdt[sw.side > 0] >= 0.005 - 1e-9)
    assert set(np.unique(sw.side)) == {-1, 1}


def test_trades_of_one_order_are_grouped():
    day = {
        "trade_T_ms": np.array([10, 10, 10, 11, 11]),
        "trade_price": np.array([100.02, 100.03, 100.05, 99.99, 99.98]),
        "trade_qty": np.array([1.0, 2.0, 0.5, 1.0, 1.0]),
        "trade_buyer_maker": np.array([False, False, False, True, True]),
        "book_E_ms": np.array([5, 10]),
        "book_bid_px": np.array([[100.00], [100.00]]),
        "book_ask_px": np.array([[100.02], [100.02]]),
    }
    sw = O.taker_sweeps(day)
    assert list(sw.side) == [1, -1]
    np.testing.assert_allclose(sw.qty_btc, [3.5, 2.0])
    # Mid before both orders is the row at E = 5 (the row at E = 10 is not strictly before T = 10).
    np.testing.assert_allclose(sw.reach_usdt, [100.05 - 100.01, 100.01 - 99.98])


def test_legacy_files_split_on_stale_gaps_and_crossed_rows():
    n = 400
    E = np.arange(n, dtype=np.int64) * 100
    E[200:] += 10_000  # a 10 s hole without synced_* intervals: split there
    bid = np.full((n, 1), 100.0)
    ask = np.full((n, 1), 100.01)
    ask[300, 0] = 99.99  # one crossed row: no return across it
    day = {
        "book_t_ms": E + 2,
        "book_E_ms": E,
        "book_bid_px": bid,
        "book_bid_qty": np.ones((n, 1)),
        "book_ask_px": ask,
        "book_ask_qty": np.ones((n, 1)),
        "book_crossed": np.zeros(n, bool),
    }
    segs = O.grid_returns(day, min_points=10)
    assert len(segs) == 3
    assert all(np.all(s.x_bps == 0.0) for s in segs)


def test_day_paths_select_the_window(tmp_path):
    for d in ("2026-11-08", "2026-11-09", "2026-11-11", "2026-11-12"):
        (tmp_path / f"{d}.npz").write_bytes(b"")
    got = [p.stem for p in O.day_paths("2026-11-09", "2026-11-11", clean_dir=tmp_path)]
    assert got == ["2026-11-09", "2026-11-11"]
    with pytest.raises(ValueError):
        O.day_paths("2026-11-11", "2026-11-09", clean_dir=tmp_path)
