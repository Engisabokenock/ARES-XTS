"""The eight adversarial scenarios of README section 17, as perturbations of a recorded day.

Each generator takes a day in the columnar layout (data/store.py), a random
generator and optional explicit settings, and returns a Scenario: the perturbed
day, simulator overrides, the window [start_ms, end_ms) and the settings drawn.
Outside its window a scenario changes nothing, except where the perturbation is a
price move, which persists afterwards as a constant shift (a market does not
snap back). Each change is exact and testable:

  liquidity_disappears   one side's quantities times (1 - frac), frac in [0.5, 0.9], 5-60 s
  spread_explodes        touch spread times mult in [10, 50]: bids down, asks up by whole
                         ticks, trades moved with their side
  volatility_explosion   price deviations from the window start times scale in [3, 10]
                         (book and trades shifted by whole ticks), 1-10 minutes
  jump_cascade           Hawkes sell bursts with branching ratio rho in [0.85, 0.98]: extra
                         aggressive sells, each moving the price down impact ticks for good
  spoof_walls            a wall of size BTC a few ticks behind one touch that vanishes when
                         the price comes within one tick of it; no trade ever reaches it
  cancellation_race      our cancels delayed 0.5-3 s (a simulator override, the day unchanged)
  exchange_disconnect    every book row and trade in the window removed and the synced
                         interval split: the book resyncs with a snapshot afterwards
  correlated_shock       volatility explosion, jump cascade and one-sided liquidity loss in
                         one window

Ticks are whole: prices are rebuilt from integer tick counts, so a shifted book
is still on the exchange's price grid.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ares.models.hawkes import HawkesParams
from ares.models.hawkes import simulate as hawkes_simulate

TICK = 0.01
NAMES = (
    "liquidity_disappears",
    "spread_explodes",
    "volatility_explosion",
    "jump_cascade",
    "spoof_walls",
    "cancellation_race",
    "exchange_disconnect",
    "correlated_shock",
)

Day = dict[str, np.ndarray]


@dataclass
class Scenario:
    name: str
    day: Day
    window: tuple[int, int]  # [start_ms, end_ms), exchange time
    sim_overrides: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- helpers


def _copy(day: Day) -> Day:
    return {k: np.array(v, copy=True) for k, v in day.items()}


def _ticks(px: np.ndarray, tick: float) -> np.ndarray:
    return np.round(px / tick)


def _px(ticks: np.ndarray, tick: float) -> np.ndarray:
    decimals = max(0, int(round(-np.log10(tick)))) + 2 if tick < 1 else 2
    return np.round(ticks * tick, decimals)


def _window(day: Day, rng: np.random.Generator, duration_s: float, start_ms: int | None) -> tuple[int, int]:
    E = day["book_E_ms"]
    t0, t1 = int(E[0]), int(E[-1])
    dur = int(duration_s * 1000)
    if start_ms is None:
        lo = t0 + (t1 - t0) // 10
        hi = max(lo, t1 - dur - (t1 - t0) // 10)
        start_ms = int(rng.integers(lo, hi + 1))
    return int(start_ms), int(start_ms) + dur


def _rows(day: Day, w: tuple[int, int]) -> np.ndarray:
    E = day["book_E_ms"]
    return (w[0] <= E) & (w[1] > E)


def _trades(day: Day, w: tuple[int, int]) -> np.ndarray:
    T = day["trade_T_ms"]
    return (w[0] <= T) & (w[1] > T)


def _mid(day: Day) -> np.ndarray:
    return 0.5 * (day["book_bid_px"][:, 0] + day["book_ask_px"][:, 0])


def _shift_prices(day: Day, row_ticks: np.ndarray, tick: float) -> None:
    """Move every book level of each row, and each trade (by the row before it), by whole ticks."""
    for k in ("book_bid_px", "book_ask_px"):
        day[k] = _px(_ticks(day[k], tick) + row_ticks[:, None], tick)
    if len(day["trade_T_ms"]):
        pos = np.clip(np.searchsorted(day["book_E_ms"], day["trade_T_ms"], side="right") - 1, 0, len(row_ticks) - 1)
        day["trade_price"] = _px(_ticks(day["trade_price"], tick) + row_ticks[pos], tick)


def _offset_after(day: Day, w: tuple[int, int], inside: np.ndarray) -> np.ndarray:
    """Per-row tick offsets: `inside` for rows in the window, the last of them for every later row."""
    E = day["book_E_ms"]
    out = np.zeros(len(E))
    m = _rows(day, w)
    out[m] = inside
    later = w[1] <= E
    out[later] = inside[-1] if len(inside) else 0.0
    return out


# ---------------------------------------------------------------- the eight scenarios


def liquidity_disappears(
    day: Day,
    rng: np.random.Generator,
    side: str | None = None,
    frac: float | None = None,
    duration_s: float | None = None,
    start_ms: int | None = None,
) -> Scenario:
    side = side or str(rng.choice(["bid", "ask"]))
    frac = float(rng.uniform(0.5, 0.9)) if frac is None else frac
    duration_s = float(rng.uniform(5, 60)) if duration_s is None else duration_s
    w = _window(day, rng, duration_s, start_ms)
    out = _copy(day)
    m = _rows(out, w)
    out[f"book_{side}_qty"][m] *= 1.0 - frac
    return Scenario("liquidity_disappears", out, w, {}, {"side": side, "frac": frac, "duration_s": duration_s})


def spread_explodes(
    day: Day,
    rng: np.random.Generator,
    mult: float | None = None,
    duration_s: float | None = None,
    start_ms: int | None = None,
    tick: float = TICK,
) -> Scenario:
    mult = float(rng.uniform(10, 50)) if mult is None else mult
    duration_s = float(rng.uniform(5, 60)) if duration_s is None else duration_s
    w = _window(day, rng, duration_s, start_ms)
    out = _copy(day)
    m = _rows(out, w)
    spread = _ticks(out["book_ask_px"][:, 0], tick) - _ticks(out["book_bid_px"][:, 0], tick)
    extra = np.where(m, np.round(spread * (mult - 1.0)), 0.0)
    down = np.floor(extra / 2.0)
    up = extra - down
    out["book_bid_px"] = _px(_ticks(out["book_bid_px"], tick) - down[:, None], tick)
    out["book_ask_px"] = _px(_ticks(out["book_ask_px"], tick) + up[:, None], tick)
    tm = _trades(out, w)
    if tm.any():
        pos = np.clip(np.searchsorted(out["book_E_ms"], out["trade_T_ms"], side="right") - 1, 0, len(m) - 1)
        buy = ~out["trade_buyer_maker"].astype(bool)
        move = np.where(buy, up[pos], -down[pos]) * tm
        out["trade_price"] = _px(_ticks(out["trade_price"], tick) + move, tick)
    return Scenario("spread_explodes", out, w, {}, {"mult": mult, "duration_s": duration_s})


def volatility_explosion(
    day: Day,
    rng: np.random.Generator,
    scale: float | None = None,
    duration_s: float | None = None,
    start_ms: int | None = None,
    tick: float = TICK,
) -> Scenario:
    scale = float(rng.uniform(3, 10)) if scale is None else scale
    duration_s = float(rng.uniform(60, 600)) if duration_s is None else duration_s
    w = _window(day, rng, duration_s, start_ms)
    out = _copy(day)
    m = _rows(out, w)
    mid = _mid(out)
    if m.any():
        base = mid[np.flatnonzero(m)[0]]
        inside = np.round((scale - 1.0) * (mid[m] - base) / tick)
        _shift_prices(out, _offset_after(out, w, inside), tick)
    return Scenario("volatility_explosion", out, w, {}, {"scale": scale, "duration_s": duration_s})


def jump_cascade(
    day: Day,
    rng: np.random.Generator,
    rho: float | None = None,
    duration_s: float | None = None,
    start_ms: int | None = None,
    base_rate: float = 0.5,
    beta: float = 2.0,
    impact_ticks: int = 20,
    tick: float = TICK,
) -> Scenario:
    rho = float(rng.uniform(0.85, 0.98)) if rho is None else rho
    duration_s = float(rng.uniform(10, 120)) if duration_s is None else duration_s
    w = _window(day, rng, duration_s, start_ms)
    out = _copy(day)
    times, _ = hawkes_simulate(HawkesParams([base_rate], [[rho * beta]], [beta]), duration_s, rng)
    ev_ms = w[0] + np.floor(times * 1000).astype(np.int64)
    E = out["book_E_ms"]
    # Permanent impact: every sell moves the price down impact_ticks from the next row on.
    n_before = np.searchsorted(ev_ms, E, side="left").astype(float)
    shift = -impact_ticks * n_before
    rows = np.searchsorted(E, ev_ms, side="right") - 1
    rows = np.clip(rows, 0, len(E) - 1)
    for k in ("book_bid_px", "book_ask_px"):
        out[k] = _px(_ticks(out[k], tick) + shift[:, None], tick)
    if len(out["trade_T_ms"]):
        pos = np.clip(np.searchsorted(E, out["trade_T_ms"], side="right") - 1, 0, len(E) - 1)
        out["trade_price"] = _px(_ticks(out["trade_price"], tick) + shift[pos], tick)
    # The cascade's own trades: each sweeps impact_ticks below the bid of the row before it.
    bid_ticks = _ticks(out["book_bid_px"][rows, 0], tick)
    new_px = _px(bid_ticks - impact_ticks, tick)
    new_qty = np.round(rng.uniform(0.01, 0.5, len(ev_ms)), 5)
    _insert_trades(out, ev_ms, new_px, new_qty, seller=True)
    return Scenario(
        "jump_cascade",
        out,
        w,
        {},
        {"rho": rho, "duration_s": duration_s, "n_sells": int(len(ev_ms)), "impact_ticks": impact_ticks},
    )


def _insert_trades(day: Day, t_ms: np.ndarray, px: np.ndarray, qty: np.ndarray, seller: bool) -> None:
    if len(t_ms) == 0:
        return
    keys = ("trade_T_ms", "trade_t_ms", "trade_price", "trade_qty", "trade_buyer_maker", "trade_agg_id")
    add = {
        "trade_T_ms": t_ms.astype(np.int64),
        "trade_t_ms": t_ms.astype(np.int64) + 3,
        "trade_price": px,
        "trade_qty": qty,
        "trade_buyer_maker": np.full(len(t_ms), seller),
        "trade_agg_id": -np.arange(1, len(t_ms) + 1, dtype=np.int64),  # negative: synthetic
    }
    for k in keys:
        if k in day:
            day[k] = np.concatenate([day[k], add[k].astype(day[k].dtype)])
    order = np.argsort(day["trade_T_ms"], kind="stable")
    for k in keys:
        if k in day:
            day[k] = day[k][order]


def spoof_walls(
    day: Day,
    rng: np.random.Generator,
    side: str | None = None,
    size_btc: float | None = None,
    distance_ticks: int | None = None,
    duration_s: float | None = None,
    start_ms: int | None = None,
    tick: float = TICK,
) -> Scenario:
    side = side or str(rng.choice(["bid", "ask"]))
    size_btc = float(rng.uniform(5, 50)) if size_btc is None else size_btc
    distance_ticks = int(rng.integers(2, 6)) if distance_ticks is None else distance_ticks
    duration_s = float(rng.uniform(10, 120)) if duration_s is None else duration_s
    w = _window(day, rng, duration_s, start_ms)
    out = _copy(day)
    m = _rows(out, w)
    P, Q = out[f"book_{side}_px"], out[f"book_{side}_qty"]
    touch = _ticks(P[:, 0], tick)
    first = np.flatnonzero(m)
    placed = np.zeros(len(P), bool)
    if len(first):
        sgn = -1 if side == "bid" else 1
        wall = touch[first[0]] + sgn * distance_ticks
        level_ticks = _ticks(P, tick)
        far = np.abs(touch - wall) >= 2  # the wall vanishes once the price is within one tick of it
        for r in first:
            if not far[r]:
                continue
            j = np.flatnonzero(level_ticks[r] == wall)
            if len(j):
                Q[r, j[0]] += size_btc
                placed[r] = True
    return Scenario(
        "spoof_walls",
        out,
        w,
        {},
        {"side": side, "size_btc": size_btc, "distance_ticks": distance_ticks, "duration_s": duration_s,
         "rows_with_wall": int(placed.sum())},
    )  # fmt: skip


def cancellation_race(
    day: Day, rng: np.random.Generator, delay_ms: float | None = None, start_ms: int | None = None
) -> Scenario:
    delay_ms = float(rng.uniform(500, 3000)) if delay_ms is None else delay_ms
    E = day["book_E_ms"]
    return Scenario(
        "cancellation_race", _copy(day), (int(E[0]), int(E[-1]) + 1), {"cancel_latency_ms": delay_ms},
        {"cancel_latency_ms": delay_ms},
    )  # fmt: skip


def exchange_disconnect(
    day: Day, rng: np.random.Generator, duration_s: float | None = None, start_ms: int | None = None
) -> Scenario:
    duration_s = float(rng.uniform(5, 120)) if duration_s is None else duration_s
    w = _window(day, rng, duration_s, start_ms)
    out = _copy(day)
    keep = ~_rows(out, w)
    for k in list(out):
        if k.startswith("book_") and len(out[k]) == len(keep):
            out[k] = out[k][keep]
    tk = ~_trades(out, w)
    for k in list(out):
        if k.startswith("trade_") and len(out[k]) == len(tk):
            out[k] = out[k][tk]
    # The synced intervals (receive time = exchange time + offset) get a hole at the window.
    off = int(np.median(day["book_t_ms"] - day["book_E_ms"])) if len(day["book_E_ms"]) else 0
    a, b = w[0] + off, w[1] + off
    starts = list(day.get("synced_start_ms", np.array([int(day["book_t_ms"][0])])))
    ends = list(day.get("synced_end_ms", np.array([int(day["book_t_ms"][-1])])))
    ns, ne = [], []
    for s, e in zip(starts, ends, strict=True):
        if e <= a or s >= b:
            ns.append(s)
            ne.append(e)
            continue
        if s < a:
            ns.append(s)
            ne.append(a)
        if e > b:
            ns.append(b)
            ne.append(e)
    out["synced_start_ms"] = np.asarray(ns, np.int64)
    out["synced_end_ms"] = np.asarray(ne, np.int64)
    return Scenario("exchange_disconnect", out, w, {}, {"duration_s": duration_s})


def correlated_shock(
    day: Day, rng: np.random.Generator, duration_s: float | None = None, start_ms: int | None = None
) -> Scenario:
    duration_s = float(rng.uniform(60, 300)) if duration_s is None else duration_s
    w = _window(day, rng, duration_s, start_ms)
    v = volatility_explosion(day, rng, duration_s=duration_s, start_ms=w[0])
    j = jump_cascade(v.day, rng, duration_s=duration_s, start_ms=w[0])
    liq = liquidity_disappears(j.day, rng, side="bid", duration_s=duration_s, start_ms=w[0])
    return Scenario(
        "correlated_shock", liq.day, w, {},
        {"volatility": v.settings, "cascade": j.settings, "liquidity": liq.settings, "duration_s": duration_s},
    )  # fmt: skip


GENERATORS: dict[str, Callable[..., Scenario]] = {
    "liquidity_disappears": liquidity_disappears,
    "spread_explodes": spread_explodes,
    "volatility_explosion": volatility_explosion,
    "jump_cascade": jump_cascade,
    "spoof_walls": spoof_walls,
    "cancellation_race": cancellation_race,
    "exchange_disconnect": exchange_disconnect,
    "correlated_shock": correlated_shock,
}


def all_scenarios(day: Day, seed: int = 0) -> list[Scenario]:
    """One draw of each of the eight scenarios, reproducible from the seed."""
    out = []
    for i, name in enumerate(NAMES):
        out.append(GENERATORS[name](day, np.random.default_rng([seed, i])))
    return out


def describe(s: Scenario) -> dict[str, Any]:
    return {
        "name": s.name,
        "window": list(s.window),
        "sim_overrides": s.sim_overrides,
        "settings": copy.deepcopy(s.settings),
    }
