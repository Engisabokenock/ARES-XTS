"""Markouts of simulated fills (execution/markout.py)."""

import numpy as np
import pytest

from ares.core.engine import FILL_DTYPE
from ares.execution.markout import markout_table, markouts

S = 1_000_000_000


def _fills():
    f = np.zeros(3, dtype=FILL_DTYPE)
    # A buy at 99.9 (mid 100), a sell at 100.1 (mid 100), a buy at 100 in regime 2 near the end.
    for i, (t, side, px, mid, reg) in enumerate(
        [(0, 1, 99.9, 100.0, 0), (2 * S, -1, 100.1, 100.0, 0), (9 * S, 1, 100.0, 100.0, 2)]
    ):
        f[i]["ts_ns"], f[i]["side"], f[i]["px_usdt"], f[i]["mid_usdt"] = t, side, px, mid
        f[i]["qty_btc"], f[i]["regime"], f[i]["liquidity"] = 1.0, reg, 0
    return f


MID_T = np.arange(0, 11) * S
MID_PX = np.array([100.0, 99.0, 100.0, 101.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])


def test_markout_values_and_censoring():
    m = markouts(_fills(), MID_T, MID_PX, 1.0)
    # Buy at 99.9, mid 1 s later 99: (99 - 99.9) / 99.9; sell at 100.1, mid 101 later: -(101 - 100.1) / 100.1.
    assert m["markout_bps"][0] == pytest.approx((99.0 - 99.9) / 99.9 * 1e4)
    assert m["markout_bps"][1] == pytest.approx(-(101.0 - 100.1) / 100.1 * 1e4)
    assert m["mid_move_bps"][0] == pytest.approx(-100.0) and m["mid_move_bps"][1] == pytest.approx(-100.0)
    assert m["valid"].tolist() == [True, True, True]
    assert markouts(_fills(), MID_T, MID_PX, 5.0)["valid"].tolist() == [True, True, False]  # 9 s + 5 s > end


def test_table_per_horizon_and_regime_and_epsilon():
    t = markout_table(_fills(), MID_T, MID_PX, (1.0, 5.0), maker_fee_rate=0.0002)
    one, five = t["horizons"]
    assert one["n"] == 3 and five["n"] == 2 and five["censored"] == 1
    assert one["adverse_share"] == pytest.approx(2 / 3)
    assert set(one["by_regime"]) == {0, 2}
    assert one["by_regime"][2]["n"] == 1
    # epsilon = maker fee (2 bps) minus the mean mid move at 5 s (0: the mid is back at 100).
    assert t["epsilon_horizon_s"] == 5.0
    assert t["epsilon_bps"] == pytest.approx(2.0)


def test_taker_fills_are_left_out():
    f = _fills()
    f["liquidity"] = 1
    t = markout_table(f, MID_T, MID_PX, (1.0,))
    assert t["n_maker_fills"] == 0 and t["horizons"][0]["n"] == 0 and t["epsilon_bps"] is None
