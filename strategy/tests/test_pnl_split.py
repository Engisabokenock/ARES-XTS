"""PnL split (backtest/pnl_split.py): spread - adverse selection - fees + inventory = total, exactly."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ares.backtest.pnl_split import mid_at, pnl_split
from ares.core.engine import FILL_DTYPE

S = 1_000_000_000


def fills(rows):
    f = np.zeros(len(rows), dtype=FILL_DTYPE)
    for i, (t, side, px, qty, fee, mid) in enumerate(rows):
        f[i]["ts_ns"], f[i]["side"], f[i]["px_usdt"], f[i]["qty_btc"] = t, side, px, qty
        f[i]["fee_usdt"], f[i]["mid_usdt"], f[i]["liquidity"] = fee, mid, 0
    return f


def result(f, start, m_T):
    cash = start - math.fsum(f["side"] * f["qty_btc"] * f["px_usdt"]) - math.fsum(f["fee_usdt"])
    return {"final_cash_usdt": cash, "final_inventory_btc": math.fsum(f["side"] * f["qty_btc"]), "final_mid_usdt": m_T}


def test_hand_example():
    # Buy 1 at 99 (mid 100), mid 98 after 5 s; sell 1 at 101 (mid 100), mid 100.5 after 5 s; end at mid 100.
    mid_t = np.array([0, 5, 10, 15, 20]) * S
    mid_px = np.array([100.0, 98.0, 100.0, 100.5, 100.0])
    f = fills([(0, 1, 99.0, 1.0, 0.1, 100.0), (10 * S, -1, 101.0, 1.0, 0.1, 100.0)])
    sp = pnl_split(f, mid_t, mid_px, result(f, 1000.0, 100.0), 1000.0, horizon_s=5.0)
    assert sp["spread_usdt"] == pytest.approx(2.0)  # 1 below the mid, 1 above it
    assert sp["adverse_selection_usdt"] == pytest.approx(
        2.0 + 0.5
    )  # bid: mid fell 2; ask: mid rose 0.5 (both against us)
    assert sp["fees_usdt"] == pytest.approx(0.2)
    assert sp["inventory_usdt"] == pytest.approx((100 - 98) - (100 - 100.5))
    assert sp["total_usdt"] == pytest.approx(101 - 99 - 0.2)
    assert sp["residual_usdt"] == pytest.approx(0.0, abs=1e-12)


def test_no_fills():
    sp = pnl_split(fills([]), np.array([0]), np.array([100.0]), result(fills([]), 10.0, 100.0), 10.0)
    assert sp["total_usdt"] == 0.0 and sp["residual_usdt"] == 0.0


def test_mid_lookup_is_the_last_at_or_before():
    mid_t, mid_px = np.array([10, 20, 30]), np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(mid_at(np.array([5, 10, 25, 30, 99]), mid_t, mid_px), [1.0, 1.0, 2.0, 3.0, 3.0])


@settings(max_examples=200, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.integers(0, 3600),
            st.sampled_from([-1, 1]),
            st.floats(90_000, 110_000),
            st.floats(1e-5, 0.01),
            st.floats(-0.01, 0.1),
            st.floats(-50, 50),
        ),
        min_size=1,
        max_size=60,
    ),
    st.floats(1.0, 30.0),
)
def test_the_identity_holds_on_random_fills(rows, horizon):
    rows = sorted(rows)
    f = fills([(t * S, side, px, qty, fee, px + off) for t, side, px, qty, fee, off in rows])
    rng = np.random.default_rng(len(rows))
    mid_t = np.arange(0, 3700, 1) * S
    mid_px = 100_000 + np.cumsum(rng.normal(0, 5, len(mid_t)))
    sp = pnl_split(f, mid_t, mid_px, result(f, 1000.0, float(mid_px[-1])), 1000.0, horizon)
    assert abs(sp["residual_usdt"]) < 1e-9 * max(1.0, float(np.sum(f["qty_btc"] * f["px_usdt"])))
