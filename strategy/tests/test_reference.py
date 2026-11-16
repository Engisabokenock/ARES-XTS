"""Python reference features (ares/features/reference.py): the same hand-computed
cases as engine/tests/test_features.cpp, plus the mirroring property."""

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ares.features import reference as F

UNIT = [1.0] * 8


def test_same_price_new_price_vanished_price():
    assert F.bid_flow([(100, 5)], [(100, 3)], 3, UNIT) == -2.0
    assert F.bid_flow([(100, 5)], [(101, 3), (100, 5)], 3, UNIT) == 3.0
    assert F.bid_flow([(100, 5), (99, 7)], [(99, 7)], 3, UNIT) == -5.0
    assert F.ask_flow([(101, 2)], [(100, 4), (101, 2)], 3, UNIT) == 4.0
    assert F.ask_flow([(101, 2), (102, 1)], [(102, 1)], 3, UNIT) == -2.0


def test_insert_at_top_and_top_consumed():
    assert F.bid_flow([(100, 2), (99, 3)], [(100.5, 1), (100, 2)], 2, UNIT) == 1.0
    assert F.bid_flow([(100, 2), (99, 3), (98, 5)], [(99, 3), (98, 5), (97, 4)], 3, UNIT) == -2.0


def test_level_leaving_the_view_is_not_a_cancel():
    assert F.bid_flow([(100, 2), (98, 5)], [(98, 5), (97, 4)], 2, UNIT) == -2.0
    assert F.bid_flow([(100, 2), (99, 3), (98, 5)], [(100, 2), (98, 5)], 3, UNIT) == -3.0


def test_weights_follow_the_rank_of_the_price_walked():
    w = [1.0, 0.5, 0.25, 0.125]
    assert F.bid_flow([(100, 2), (99, 3)], [(100.5, 1), (100, 3)], 2, w) == 1.5
    lw = F.level_weights(3, 0.5)
    assert len(lw) == 6
    assert sum(lw[:3]) == pytest.approx(1.0)


def test_microprice_imbalance_and_ewma():
    mp = F.microprice(100.0, 9.0, 101.0, 1.0)
    assert mp == pytest.approx((100.0 + 101.0 * 9.0) / 10.0)
    bids, asks = [(100, 2), (99, 3)], [(101, 1), (102, 4)]
    assert F.depth_imbalance(bids, asks, 2) == 0.0
    assert F.depth_imbalance(bids, asks, 1) == pytest.approx(1 / 3)
    assert F.ewma_alpha(30.0, 30.0) == pytest.approx(0.5)
    assert F.ewma_alpha(1.0, 0.0) == 1.0


def test_engine_multilevel_ofi_and_volatility_units():
    fe = F.FeatureEngine(F.FeatureConfig(levels=2, ofi_level_decay=0.5))
    assert not fe.update([(100, 2), (99, 3)], [(101, 1), (102, 4)], 0.0).ready
    f = fe.update([(100, 3), (99, 3)], [(101, 1), (102, 5)], 0.1)
    assert f.ready
    assert f.ofi == pytest.approx((2 / 3) * 1.0 - (1 / 3) * 1.0, abs=1e-12)
    assert f.ofi_norm == pytest.approx(1.0)
    r = math.log(f.microprice / F.microprice(100, 2, 101, 1))
    assert f.var_rate == pytest.approx(r * r / 0.1)
    assert f.sigma == pytest.approx(f.microprice * math.sqrt(f.var_rate))


def test_engine_rejects_invalid_books_and_cleans_input():
    fe = F.FeatureEngine()
    assert not fe.update([(100, 1)], [], 0.0).ready
    assert not fe.update([(100, 1)], [(100, 1)], 0.1).ready  # locked
    # NaN padding and zero quantities are dropped, as the C++ book drops them.
    assert F.clean_view([(99, 1), (float("nan"), 0), (100, 2), (98, 0)], desc=True) == [(100.0, 2.0), (99.0, 1.0)]


level = st.tuples(st.integers(1, 15), st.integers(0, 8))
step = st.tuples(st.lists(level, max_size=6), st.lists(level, max_size=6))


@settings(max_examples=200, deadline=None)
@given(st.lists(step, min_size=2, max_size=12))
def test_mirroring_the_book_negates_ofi(steps):
    """A bid at p becomes an ask at C - p: OFI and imbalance flip sign, microprice reflects."""
    C = 2000.0
    fe = F.FeatureEngine(F.FeatureConfig(levels=4, imbalance_levels=3))
    fm = F.FeatureEngine(F.FeatureConfig(levels=4, imbalance_levels=3))
    for t, (bd, ad) in enumerate(steps):
        bids = [(1000.0 - d, 0.25 * q) for d, q in bd]
        asks = [(1000.0 + d, 0.25 * q) for d, q in ad]
        f = fe.update(bids, asks, 0.1 * t)
        g = fm.update([(C - p, q) for p, q in asks], [(C - p, q) for p, q in bids], 0.1 * t)
        assert f.ready == g.ready
        if f.ready:
            assert g.ofi == -f.ofi
            assert g.imbalance == -f.imbalance
            assert g.microprice == pytest.approx(C - f.microprice, abs=1e-9)


def test_engine_does_not_diff_across_an_invalid_book():
    fe = F.FeatureEngine(F.FeatureConfig(levels=2))
    fe.update([(100, 2)], [(101, 1)], 0.0)
    before = fe.update([(100, 3)], [(100.5, 1)], 0.1)
    assert before.ready and before.var_rate > 0.0
    assert not fe.update([(100, 1)], [], 0.2).ready  # mid-resync
    f = fe.update([(90, 50)], [(91, 70)], 0.3)
    assert not f.ready and f.var_rate == before.var_rate  # no return across the gap
    g = fe.update([(90, 51)], [(91, 70)], 0.4)
    assert g.ready and g.ofi == pytest.approx(1.0 / 1.7)  # only the new 1 BTC
    fe.break_continuity()
    assert not fe.update([(90, 500)], [(91, 70)], 0.5).ready


def test_update_returns_a_snapshot():
    fe = F.FeatureEngine(F.FeatureConfig(levels=2))
    a = fe.update([(100, 2)], [(101, 1)], 0.0)
    b = fe.update([(100, 3)], [(101, 1)], 0.1)
    assert not a.ready and b.ready  # a is not changed by the later update
