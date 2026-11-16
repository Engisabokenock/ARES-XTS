"""Where the money came from (README section 17): an exact PnL decomposition.

For fill i with side s_i (+1 bought, -1 sold), size q_i, price p_i and fee f_i,
m_i the mid when it filled, m_i^H the mid H seconds later (the last mid at or
before t_i + H, capped at the end of the day) and m_T the final mid:

    spread captured     sum s_i q_i (m_i - p_i)        what the quote earned against the mid
    adverse selection   -sum s_i q_i (m_i^H - m_i)     how far the mid moved against us within H
    fees                sum f_i
    inventory           sum s_i q_i (m_T - m_i^H)      what holding the position did afterwards

    total = spread - adverse selection - fees + inventory
          = sum s_i q_i (m_T - p_i) - sum f_i
          = final cash + final inventory * m_T - starting cash

which is the simulator's PnL marked at its final mid. The identity is exact by
construction (each fill's terms telescope); every sum is taken with math.fsum
and the residual against the engine's own total is reported (it is rounding,
around 1e-12 USDT).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def mid_at(t_ns: np.ndarray, mid_t: np.ndarray, mid_px: np.ndarray) -> np.ndarray:
    """The last mid at or before each time (the first mid for earlier times)."""
    pos = np.searchsorted(mid_t, t_ns, side="right") - 1
    return mid_px[np.clip(pos, 0, len(mid_px) - 1)]


def pnl_split(
    fills: np.ndarray,
    mid_t: np.ndarray,
    mid_px: np.ndarray,
    result: dict[str, Any],
    start_cash: float,
    horizon_s: float = 5.0,
) -> dict[str, Any]:
    """Decompose a simulated day's PnL; `result` is the AresSimResult dict (final cash, inventory, mid)."""
    m_T = float(result["final_mid_usdt"])
    engine_total = float(result["final_cash_usdt"]) + float(result["final_inventory_btc"]) * m_T - start_cash
    if len(fills) == 0:
        return {
            "spread_usdt": 0.0,
            "adverse_selection_usdt": 0.0,
            "fees_usdt": 0.0,
            "inventory_usdt": 0.0,
            "total_usdt": 0.0,
            "engine_total_usdt": engine_total,
            "residual_usdt": engine_total,
            "horizon_s": horizon_s,
            "n_fills": 0,
        }
    s = fills["side"].astype(float)
    q = fills["qty_btc"].astype(float)
    p = fills["px_usdt"].astype(float)
    m0 = fills["mid_usdt"].astype(float)
    t_end = int(mid_t[-1]) if len(mid_t) else int(fills["ts_ns"].max())
    tH = np.minimum(fills["ts_ns"].astype(np.int64) + int(round(horizon_s * 1e9)), t_end)
    mH = mid_at(tH, mid_t, mid_px)
    # A fill after the last recorded mid (rare: an order arriving at the very end) has no later mid.
    mH = np.where(fills["ts_ns"] >= t_end, m_T, mH)
    spread = math.fsum(s * q * (m0 - p))
    adverse = -math.fsum(s * q * (mH - m0))
    fees = math.fsum(fills["fee_usdt"].astype(float))
    inventory = math.fsum(s * q * (m_T - mH))
    total = math.fsum([spread, -adverse, -fees, inventory])
    by_liquidity = {}
    for name, liq in (("maker", 0), ("taker", 1)):
        sel = fills["liquidity"] == liq
        by_liquidity[name] = {
            "n": int(sel.sum()),
            "spread_usdt": math.fsum((s * q * (m0 - p))[sel]),
            "fees_usdt": math.fsum(fills["fee_usdt"][sel].astype(float)),
        }
    return {
        "spread_usdt": spread,
        "adverse_selection_usdt": adverse,
        "fees_usdt": fees,
        "inventory_usdt": inventory,
        "total_usdt": total,
        "engine_total_usdt": engine_total,
        "residual_usdt": total - engine_total,
        "horizon_s": horizon_s,
        "n_fills": int(len(fills)),
        "by_liquidity": by_liquidity,
    }
