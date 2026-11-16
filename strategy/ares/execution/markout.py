"""Markouts of fills (README sections 9 and 17).

For a fill with side s (+1 bought, -1 sold) at price p, mid m_0 at the fill and
m_h the mid h seconds later:

    markout_h      = s (m_h - p) / p * 1e4      bps: what the fill is worth after h, vs its price
    mid_move_h     = s (m_h - m_0) / m_0 * 1e4  bps: the adverse-selection part (negative = picked off)

Fills less than h before the end of the data have no m_h and are left out of
that horizon (counted as censored). Reported per horizon and per regime (the
most likely regime at the fill), with

    epsilon = maker fee + expected adverse move at the first horizon >= 5 s

the cost per unit a quote must clear (README section 9: eps = maker fee +
expected markout).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ares.backtest.pnl_split import mid_at


def markouts(fills: np.ndarray, mid_t: np.ndarray, mid_px: np.ndarray, horizon_s: float) -> dict[str, np.ndarray]:
    """Per-fill markout and mid move at one horizon, with a mask of fills that have a mid h later."""
    t = fills["ts_ns"].astype(np.int64)
    h_ns = int(round(horizon_s * 1e9))
    have = t + h_ns <= (int(mid_t[-1]) if len(mid_t) else -1)
    mh = mid_at(t + h_ns, mid_t, mid_px)
    s = fills["side"].astype(float)
    p = fills["px_usdt"].astype(float)
    m0 = fills["mid_usdt"].astype(float)
    return {"markout_bps": s * (mh - p) / p * 1e4, "mid_move_bps": s * (mh - m0) / m0 * 1e4, "valid": have}


def _stats(mk: np.ndarray, mv: np.ndarray, w: np.ndarray) -> dict[str, Any]:
    n = int(len(mk))
    if n == 0:
        return {"n": 0, "mean_bps": None, "median_bps": None, "mean_mid_move_bps": None, "adverse_share": None}
    return {
        "n": n,
        "mean_bps": float(np.average(mk, weights=w)),
        "median_bps": float(np.median(mk)),
        "mean_mid_move_bps": float(np.average(mv, weights=w)),
        "adverse_share": float(np.mean(mv < 0)),
    }


def markout_table(
    fills: np.ndarray,
    mid_t: np.ndarray,
    mid_px: np.ndarray,
    horizons_s: tuple[float, ...] = (1.0, 5.0, 30.0),
    maker_fee_rate: float = 0.0,
) -> dict[str, Any]:
    """Size-weighted markouts per horizon, overall and per regime, and epsilon."""
    rows = []
    maker = fills[fills["liquidity"] == 0] if len(fills) else fills
    for h in horizons_s:
        if len(maker) == 0:
            rows.append(
                {"horizon_s": h, **_stats(np.zeros(0), np.zeros(0), np.zeros(0)), "censored": 0, "by_regime": {}}
            )
            continue
        m = markouts(maker, mid_t, mid_px, h)
        v = m["valid"]
        w = maker["qty_btc"].astype(float)
        by_regime = {}
        for z in np.unique(maker["regime"]):
            sel = v & (maker["regime"] == z)
            by_regime[int(z)] = _stats(m["markout_bps"][sel], m["mid_move_bps"][sel], w[sel])
        rows.append(
            {
                "horizon_s": h,
                **_stats(m["markout_bps"][v], m["mid_move_bps"][v], w[v]),
                "censored": int((~v).sum()),
                "by_regime": by_regime,
            }
        )
    eps_row = next((r for r in rows if r["horizon_s"] >= 5.0), rows[-1] if rows else None)
    eps = None
    if eps_row is not None and eps_row["mean_mid_move_bps"] is not None:
        eps = maker_fee_rate * 1e4 - eps_row["mean_mid_move_bps"]
    return {
        "horizons": rows,
        "epsilon_bps": eps,
        "epsilon_horizon_s": eps_row["horizon_s"] if eps_row else None,
        "n_maker_fills": int(len(maker)),
    }
