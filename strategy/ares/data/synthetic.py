"""Synthetic recorded days with known parameters, in the daily columnar format.

The book and trades are generated from a regime-switching jump-diffusion
(models/regime.py) and an exponential fill curve (models/fills.py), so every
estimator can be checked end to end against the truth: returns -> HMM fit,
taker reaches -> k and A, recorded day -> backtest.

Construction, per 100 ms step i (exchange time E_i = start + 100 i ms):

  * regime z_i from the Markov chain (optionally forced inside windows, e.g. a
    liquidation cascade for the crash test), return x_i from state z_i
  * price P_i = mid0 exp(sum x / 1e4); best bid b = floor(P / tick) ticks, best
    ask b + 1, touch quantities in the ratio that makes the microprice exactly
    P_i, deeper levels one tick apart with fixed quantities
  * taker orders on each side ~ Poisson(A_z dt), reach ~ Exp(k_z) from the mid
    of the row before them, printed at the first tick at or beyond that reach
    (never inside the touch), at a time strictly between two rows; a share
    `informed` of them trade in the direction of the coming price move

Gaps remove rows and split the synced intervals, as a disconnect would.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ares.data.quality import day_start_ms
from ares.models.regime import JumpHMMParams

DT_MS = 100


@dataclass
class SyntheticTruth:
    states: np.ndarray  # regime per 100 ms step
    x_bps: np.ndarray  # return per step
    price: np.ndarray  # microprice per row (USDT)
    n_sweeps: int


def _round_px(ticks: np.ndarray, tick: float) -> np.ndarray:
    decimals = max(0, int(round(-np.log10(tick)))) if tick < 1 else 0
    return np.round(ticks * tick, decimals + 2)


def synthetic_day(
    date: str,
    hmm: JumpHMMParams,
    fill_k: list[float],
    fill_A: list[float],
    hours: float = 24.0,
    start_hour: float = 0.0,
    mid0: float = 100_000.0,
    tick: float = 0.01,
    levels: int = 10,
    seed: int = 0,
    force: list[tuple[float, float, int]] | None = None,
    gaps: list[tuple[float, float]] | None = None,
    informed: float = 0.0,
    informed_horizon_s: float = 1.0,
) -> tuple[dict[str, np.ndarray], SyntheticTruth]:
    """Arrays in the store.save_day layout, and the truth. force/gaps: (start_s, end_s[, state]) from start."""
    rng = np.random.default_rng(seed)
    n = int(round(hours * 3600 * 1000 / DT_MS))
    K = hmm.n_states
    dt = DT_MS / 1000.0
    # Regimes.
    z = np.empty(n, dtype=np.int64)
    z[0] = rng.choice(K, p=hmm.pi0)
    cum = np.cumsum(hmm.A, axis=1)
    u = rng.random(n)
    for t in range(1, n):
        z[t] = min(int(np.searchsorted(cum[z[t - 1]], u[t])), K - 1)
    for a, b, state in force or []:
        z[int(a / dt) : int(b / dt)] = state
    # Returns (bps); the first row is the starting price.
    lam_dt = hmm.lam[z] * dt
    jumps = rng.poisson(lam_dt).astype(float)
    x = hmm.mu[z] * dt + hmm.sigma[z] * np.sqrt(dt) * rng.standard_normal(n)
    x += jumps * hmm.mu_j[z] + np.sqrt(jumps) * hmm.sigma_j[z] * rng.standard_normal(n)
    x[0] = 0.0
    price = mid0 * np.exp(np.cumsum(x) / 1e4)

    t0 = day_start_ms(date) + int(start_hour * 3_600_000)
    E = t0 + np.arange(n, dtype=np.int64) * DT_MS
    b = np.floor(price / tick).astype(np.int64)
    f = np.clip(price / tick - b, 1e-3, 1 - 1e-3)
    j = np.arange(levels)
    bid_ticks = b[:, None] - j[None, :]
    ask_ticks = b[:, None] + 1 + j[None, :]
    bid_px = _round_px(bid_ticks.astype(float), tick)
    ask_px = _round_px(ask_ticks.astype(float), tick)
    deep = 0.5 + 0.1 * j[None, 1:]
    bid_qty = np.concatenate([2.0 * f[:, None], np.broadcast_to(deep, (n, levels - 1))], axis=1)
    ask_qty = np.concatenate([2.0 * (1.0 - f)[:, None], np.broadcast_to(deep, (n, levels - 1))], axis=1)
    mid = 0.5 * (bid_px[:, 0] + ask_px[:, 0])

    # Taker orders between row i-1 and row i, against the book of row i-1. An informed
    # order (probability `informed`) trades in the direction of the price move over the
    # next `informed_horizon_s`: the adverse selection a quote at the touch suffers.
    k = np.asarray(fill_k, dtype=float)[z]
    A = np.asarray(fill_A, dtype=float)[z]
    h = max(1, int(informed_horizon_s / dt))
    ahead = np.sign(price[np.minimum(np.arange(n) + h, n - 1)] - price)
    cnt_all = rng.poisson(2.0 * A[:-1] * dt)
    rows_all = np.repeat(np.arange(n - 1), cnt_all)
    random_side = np.where(rng.random(len(rows_all)) < 0.5, 1, -1)
    told = (rng.random(len(rows_all)) < informed) & (ahead[rows_all] != 0)
    side_all = np.where(told, ahead[rows_all], random_side).astype(int)
    T, P, Q, BM = [], [], [], []
    for side in (+1, -1):
        rows = rows_all[side_all == side]
        reach = rng.exponential(1.0 / k[rows])
        if side > 0:
            ticks = np.maximum(np.ceil((mid[rows] + reach) / tick - 1e-9), ask_ticks[rows, 0])
        else:
            ticks = np.minimum(np.floor((mid[rows] - reach) / tick + 1e-9), bid_ticks[rows, 0])
        T.append(E[rows] + 1 + rng.integers(0, DT_MS - 1, len(rows)))
        P.append(_round_px(ticks.astype(float), tick))
        Q.append(np.round(rng.uniform(0.0001, 0.05, len(rows)), 5))
        BM.append(np.full(len(rows), side < 0))
    T_all = np.concatenate(T)
    order = np.argsort(T_all, kind="stable")
    trade_T = T_all[order]
    trade_px = np.concatenate(P)[order]
    trade_qty = np.concatenate(Q)[order]
    trade_bm = np.concatenate(BM)[order]

    keep = np.ones(n, bool)
    tkeep = np.ones(len(trade_T), bool)
    intervals = []
    cur = int(E[0])
    for a, bb in sorted(gaps or []):
        ga, gb = t0 + int(a * 1000), t0 + int(bb * 1000)
        keep &= ~((ga <= E) & (gb > E))
        tkeep &= ~((trade_T >= ga) & (trade_T < gb))
        intervals.append((cur, ga))
        cur = gb
    intervals.append((cur, int(E[-1]) + 3))
    recv = E + 3  # receive time: a constant 3 ms behind the exchange
    arrays = {
        "book_t_ms": recv[keep],
        "book_E_ms": E[keep],
        "book_update_id": np.arange(n, dtype=np.int64)[keep] + 1,
        "book_bid_px": bid_px[keep],
        "book_bid_qty": bid_qty[keep],
        "book_ask_px": ask_px[keep],
        "book_ask_qty": ask_qty[keep],
        "book_crossed": np.zeros(int(keep.sum()), bool),
        "trade_t_ms": trade_T[tkeep] + 3,
        "trade_T_ms": trade_T[tkeep],
        "trade_agg_id": np.arange(int(tkeep.sum()), dtype=np.int64) + 1,
        "trade_price": trade_px[tkeep],
        "trade_qty": trade_qty[tkeep],
        "trade_buyer_maker": trade_bm[tkeep],
        "synced_start_ms": np.asarray([a + 3 for a, _ in intervals], dtype=np.int64),
        "synced_end_ms": np.asarray([bb + 3 for _, bb in intervals], dtype=np.int64),
    }
    return arrays, SyntheticTruth(z, x, price, int(tkeep.sum()))


def save_synthetic_day(path: str | Path, arrays: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def lcg_day(
    date: str, minutes: int = 60, levels: int = 3, seed: int = 12345, tick: float = 0.01
) -> dict[str, np.ndarray]:
    """A recorded day built from integer arithmetic only (a 64-bit LCG): bit-identical on every platform.

    Used by the golden-replay test: no numpy random streams or libm calls go into the
    events, so a change in the replayed PnL is a change in the simulator, not in the data.
    Mid walks by -2..+2 ticks per 100 ms row; one taker order on average every 0.3 s, reach
    1..60 ticks; touch quantities vary with the walk.
    """
    state = seed & 0xFFFFFFFFFFFFFFFF

    def nxt() -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return state >> 33

    n = minutes * 600
    t0 = day_start_ms(date)
    b = 10_000_000  # best bid in ticks (100 000.00 USDT)
    E, bids, asks, bq, aq = [], [], [], [], []
    T, P, Q, BM = [], [], [], []
    for i in range(n):
        b += int(nxt() % 5) - 2
        e = t0 + i * DT_MS
        E.append(e)
        bids.append([b - j for j in range(levels)])
        asks.append([b + 1 + j for j in range(levels)])
        bq.append([1 + int(nxt() % 900) / 100.0] + [0.5 + 0.25 * j for j in range(1, levels)])
        aq.append([1 + int(nxt() % 900) / 100.0] + [0.5 + 0.25 * j for j in range(1, levels)])
        if nxt() % 3 == 0:
            buy = nxt() % 2 == 0
            reach = 1 + int(nxt() % 60)
            T.append(e + 1 + int(nxt() % 98))
            P.append(b + reach if buy else b + 1 - reach)
            Q.append(1 + int(nxt() % 500))
            BM.append(not buy)
    arrays = {
        "book_t_ms": np.asarray(E, np.int64) + 3,
        "book_E_ms": np.asarray(E, np.int64),
        "book_update_id": np.arange(1, n + 1, dtype=np.int64),
        "book_bid_px": _round_px(np.asarray(bids, float), tick),
        "book_bid_qty": np.asarray(bq, float),
        "book_ask_px": _round_px(np.asarray(asks, float), tick),
        "book_ask_qty": np.asarray(aq, float),
        "book_crossed": np.zeros(n, bool),
        "trade_t_ms": np.asarray(T, np.int64) + 3,
        "trade_T_ms": np.asarray(T, np.int64),
        "trade_agg_id": np.arange(1, len(T) + 1, dtype=np.int64),
        "trade_price": _round_px(np.asarray(P, float), tick),
        "trade_qty": np.asarray(Q, float) / 10_000.0,
        "trade_buyer_maker": np.asarray(BM, bool),
        "synced_start_ms": np.asarray([t0 + 3], np.int64),
        "synced_end_ms": np.asarray([E[-1] + 3], np.int64),
    }
    return arrays
