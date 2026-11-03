"""Python reference of the quote formula: closed form, blending and safety rules."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ares.control import avellaneda as AS


def _cfg(**kw):
    base = dict(
        gamma=0.05, tau_s=60.0, tick=0.01, lot=0.00001, base_size=0.001, q_max=0.01, maker_fee=0.0, pull_threshold=0.6
    )
    base.update(kw)
    return AS.QuoteConfig(**base)


CALM = AS.RegimeInputs(pi=[1.0, 0.0, 0.0], sigma_bps=[1.0, 3.0, 10.0], k=[2.0, 1.0, 0.5])


def test_closed_form():
    s, q, g, tau, k = 50_000.0, 0.004, 0.05, 60.0, 2.0
    sigma = s * 1e-4
    out = AS.compute_quotes(AS.MarketInputs(s, q), CALM, _cfg())
    assert out.reservation == pytest.approx(s - q * g * sigma**2 * tau, rel=1e-15)
    assert out.total_spread == pytest.approx(g * sigma**2 * tau + 2 / g * math.log(1 + g / k), rel=1e-15)
    assert out.bid <= out.reservation - out.total_spread / 2 + 1e-9
    assert out.ask >= out.reservation + out.total_spread / 2 - 1e-9


def test_spread_widens_with_volatility_and_falls_with_k():
    lo = AS.as_total_spread(0.05, 5.0, 60.0, 2.0)
    assert AS.as_total_spread(0.05, 10.0, 60.0, 2.0) > lo
    assert AS.as_total_spread(0.05, 5.0, 60.0, 4.0) < lo


def test_small_gamma_limit():
    # As gamma -> 0 the spread tends to 2/k and the inventory skew vanishes.
    assert AS.as_total_spread(1e-9, 0.01, 60.0, 2.0) == pytest.approx(1.0, rel=1e-8)
    assert AS.as_reservation(50_000.0, 0.01, 1e-12, 5.0, 60.0) == pytest.approx(50_000.0, abs=1e-6)


def test_safety_rules():
    liq = AS.RegimeInputs(pi=[0.2, 0.1, 0.7], sigma_bps=CALM.sigma_bps, k=CALM.k)
    assert AS.compute_quotes(AS.MarketInputs(50_000.0), liq, _cfg()).reason == AS.PULLED_LIQUIDATION
    capped = AS.compute_quotes(AS.MarketInputs(50_000.0, q=0.01), CALM, _cfg())
    assert not capped.bid_on and capped.ask_on and capped.reason & AS.INVENTORY_CAP_BID
    fee = AS.compute_quotes(AS.MarketInputs(50_000.0), CALM, _cfg(maker_fee=0.01))
    assert fee.reason == AS.FEE_FLOOR and not fee.bid_on
    bad = AS.compute_quotes(AS.MarketInputs(0.0), CALM, _cfg())
    assert bad.reason == AS.BAD_INPUT


prices = st.floats(1_000.0, 200_000.0)
inventories = st.floats(-0.01, 0.01)


@given(s=prices, q=inventories, dq=st.floats(1e-4, 0.005))
def test_more_inventory_never_raises_the_quotes(s, q, dq):
    """Property: leaning against inventory is monotone (long -> lower quotes)."""
    lo = AS.compute_quotes(AS.MarketInputs(s, q=q), CALM, _cfg(q_max=1.0))
    hi = AS.compute_quotes(AS.MarketInputs(s, q=q + dq), CALM, _cfg(q_max=1.0))
    assert hi.reservation <= lo.reservation
    assert hi.bid <= lo.bid + 1e-9 and hi.ask <= lo.ask + 1e-9


@given(s=prices, q=inventories, bb=st.floats(-5.0, 5.0), width=st.floats(0.01, 5.0))
def test_quotes_never_cross_the_touch_or_breach_the_cap(s, q, bb, width):
    """Property: post-only clamp and inventory cap hold for any book and inventory."""
    best_bid, best_ask = s + bb, s + bb + width
    out = AS.compute_quotes(AS.MarketInputs(s, q=q, best_bid=best_bid, best_ask=best_ask), CALM, _cfg())
    if out.bid_on:
        assert out.bid <= best_ask - 0.01 + 1e-9
        assert q + out.bid_size <= 0.01 + 1e-12
    if out.ask_on:
        assert out.ask >= best_bid + 0.01 - 1e-9
        assert q - out.ask_size >= -0.01 - 1e-12
    if out.bid_on and out.ask_on:
        assert out.bid < out.ask


def test_alpha_skew_shifts_reservation():
    up = AS.RegimeInputs(pi=CALM.pi, sigma_bps=CALM.sigma_bps, k=CALM.k, alpha=1.0)
    flat = AS.compute_quotes(AS.MarketInputs(50_000.0), CALM, _cfg(c_alpha=0.1))
    lean = AS.compute_quotes(AS.MarketInputs(50_000.0), up, _cfg(c_alpha=0.1))
    assert lean.reservation - flat.reservation == pytest.approx(0.1 * flat.sigma * math.sqrt(60.0))
