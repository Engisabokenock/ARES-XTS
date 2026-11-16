"""From daily columnar files to what the models are fitted on.

    returns   x_t = 1e4 * ln(m_t / m_{t-1}), the microprice log-return in bps over
              each dt (100 ms) step of a grid in exchange time. m_t is the
              microprice of the last book row with event time <= t. The grid
              lives inside one continuous stretch of book (a synced interval);
              no return is ever computed across a gap, a resync or a crossed
              book, so each stretch is its own sequence for the HMM.
    sweeps    one taker order = the consecutive trades with the same trade time
              and aggressor (an order walking several levels prints one
              aggTrade per level); its reach is how far its last price went
              from the mid just before it: px - mid for a buy, mid - px for a
              sell, in USDT. The fill-intensity fit (models/fills.py) uses these.

Older files without synced_* intervals are split wherever two book rows are
more than STALE_MS apart (the risk table's stale-data threshold).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as _date
from datetime import timedelta
from pathlib import Path

import numpy as np

from ares.core.paths import DATA_DIR
from ares.data.quality import high_vol_windows, microprice
from ares.data.store import load

STALE_MS = 5_000
DT_MS = 100


@dataclass
class Segment:
    """One continuous stretch: grid times (n+1, exchange ms) and the n returns between them."""

    t_ms: np.ndarray
    x_bps: np.ndarray
    mid0: float  # microprice at the first grid point, USDT


@dataclass
class Sweeps:
    t_ms: np.ndarray  # trade time of the order
    side: np.ndarray  # +1 buyer took asks, -1 seller hit bids
    reach_usdt: np.ndarray  # distance from the mid before it to its last price (clipped at 0)
    qty_btc: np.ndarray
    mid_before: np.ndarray


@dataclass
class DayObs:
    date: str
    path: Path
    segments: list[Segment]
    sweeps: Sweeps
    windows: list[dict] = field(default_factory=list)  # high-volatility windows (quality.high_vol_windows)
    t_first_ms: int = 0
    t_last_ms: int = 0

    @property
    def n_obs(self) -> int:
        return int(sum(len(s.x_bps) for s in self.segments))

    @property
    def sequences(self) -> list[np.ndarray]:
        return [s.x_bps for s in self.segments]


def day_paths(date_from: str, date_to: str, symbol: str = "BTCUSDT", clean_dir: str | Path | None = None) -> list[Path]:
    """Daily files for every date in [date_from, date_to] that exists, in date order."""
    d0, d1 = _date.fromisoformat(date_from), _date.fromisoformat(date_to)
    if d1 < d0:
        raise ValueError(f"--to {date_to} is before --from {date_from}")
    base = Path(clean_dir) if clean_dir is not None else DATA_DIR / "clean" / symbol
    out = []
    d = d0
    while d <= d1:
        p = base / f"{d.isoformat()}.npz"
        if p.exists():
            out.append(p)
        d += timedelta(days=1)
    return out


def book_microprice(day: dict[str, np.ndarray]) -> np.ndarray:
    """Top-of-book microprice per book row; NaN where the row is crossed or a side is missing."""
    bp, bq = day["book_bid_px"][:, 0], day["book_bid_qty"][:, 0]
    ap, aq = day["book_ask_px"][:, 0], day["book_ask_qty"][:, 0]
    m = microprice(bp, bq, ap, aq)
    bad = ~np.isfinite(bp) | ~np.isfinite(ap) | (bq <= 0) | (aq <= 0) | (bp >= ap)
    if "book_crossed" in day:
        bad |= day["book_crossed"].astype(bool)
    return np.where(bad, np.nan, m)


def row_segments(day: dict[str, np.ndarray]) -> list[tuple[int, int]]:
    """[start, end) row ranges of continuous book: inside one synced interval, no row gap over STALE_MS."""
    t = day["book_t_ms"]
    n = len(t)
    if n == 0:
        return []
    if "synced_start_ms" in day and len(day["synced_start_ms"]):
        cuts = []
        for a, b in zip(day["synced_start_ms"], day["synced_end_ms"], strict=True):
            i, j = np.searchsorted(t, a, "left"), np.searchsorted(t, b, "right")
            if j > i:
                cuts.append((int(i), int(j)))
    else:
        cuts = [(0, n)]
    out = []
    for i, j in cuts:
        brk = np.flatnonzero(np.diff(t[i:j]) > STALE_MS) + 1 + i
        edges = [i, *brk.tolist(), j]
        out += [(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]
    return out


def grid_returns(day: dict[str, np.ndarray], dt_ms: int = DT_MS, min_points: int = 50) -> list[Segment]:
    """Microprice returns on a dt grid in exchange time, one Segment per continuous stretch.

    A crossed or one-sided row ends a stretch (the next valid row starts a new one).
    Stretches with fewer than min_points returns are dropped.
    """
    E = day["book_E_ms"].astype(np.int64)
    m = book_microprice(day)
    out: list[Segment] = []
    for a, b in row_segments(day):
        ok = np.isfinite(m[a:b])
        # Split further at invalid rows.
        idx = np.arange(a, b)
        runs = np.split(idx, np.flatnonzero(np.diff(ok.astype(np.int8)) != 0) + 1)
        for run in runs:
            if len(run) == 0 or not np.isfinite(m[run[0]]):
                continue
            e = np.maximum.accumulate(E[run])
            g0 = -(-int(e[0]) // dt_ms) * dt_ms
            g1 = (int(e[-1]) // dt_ms) * dt_ms
            if g1 - g0 < dt_ms * min_points:
                continue
            grid = np.arange(g0, g1 + 1, dt_ms, dtype=np.int64)
            pos = np.searchsorted(e, grid, side="right") - 1
            mg = m[run][pos]
            x = 1e4 * np.diff(np.log(mg))
            out.append(Segment(grid, x, float(mg[0])))
    return out


def taker_sweeps(day: dict[str, np.ndarray]) -> Sweeps:
    """Group trades into taker orders and measure each one's reach from the mid before it."""
    T = day["trade_T_ms"].astype(np.int64)
    if len(T) == 0:
        z = np.zeros(0)
        return Sweeps(np.zeros(0, np.int64), np.zeros(0, np.int8), z, z, z)
    px, qty = day["trade_price"].astype(float), day["trade_qty"].astype(float)
    side = np.where(day["trade_buyer_maker"].astype(bool), -1, 1).astype(np.int8)
    new = np.ones(len(T), bool)
    new[1:] = (T[1:] != T[:-1]) | (side[1:] != side[:-1])
    start = np.flatnonzero(new)
    group = np.cumsum(new) - 1
    q = np.bincount(group, weights=qty)
    # The extreme price of a sweep: max for a buy, min for a sell.
    ext = np.where(
        side[start] > 0,
        np.maximum.reduceat(px, start),
        np.minimum.reduceat(px, start),
    )
    E = day["book_E_ms"].astype(np.int64)
    bid, ask = day["book_bid_px"][:, 0], day["book_ask_px"][:, 0]
    mid = 0.5 * (bid + ask)
    t0 = T[start]
    pos = np.searchsorted(E, t0, side="left") - 1  # last book row strictly before the trade
    valid = (pos >= 0) & np.isfinite(mid[np.maximum(pos, 0)])
    mb = np.where(valid, mid[np.maximum(pos, 0)], np.nan)
    reach = np.where(side[start] > 0, ext - mb, mb - ext)
    keep = valid & np.isfinite(reach)
    return Sweeps(t0[keep], side[start][keep], np.maximum(reach[keep], 0.0), q[keep], mb[keep])


def load_day_obs(path: str | Path, dt_ms: int = DT_MS, min_points: int = 50) -> DayObs:
    path = Path(path)
    day = load(path)
    segs = grid_returns(day, dt_ms, min_points)
    sw = taker_sweeps(day)
    m = book_microprice(day)
    ok = np.isfinite(m)
    vol = high_vol_windows(day["book_t_ms"][ok], m[ok]) if ok.any() else {"windows": []}
    t = day["book_E_ms"]
    return DayObs(
        date=path.stem,
        path=path,
        segments=segs,
        sweeps=sw,
        windows=vol["windows"],
        t_first_ms=int(t[0]) if len(t) else 0,
        t_last_ms=int(t[-1]) if len(t) else 0,
    )
