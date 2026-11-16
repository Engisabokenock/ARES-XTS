"""Python reference of the C++ microstructure features.

Mirrors engine/include/ares/features.hpp line for line, in plain loops so it can
be read against the C++ and against README section 4. It is not used on the hot
path; strategy/tests/test_equivalence.py requires the two to agree to 1e-9 on
every book state of a stream. Change both together.

A view is the top levels of one side, best first, as (price USDT, qty BTC) pairs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace

Level = tuple[float, float]


def side_flow(
    prev: Sequence[Level],
    curr: Sequence[Level],
    k: int,
    w: Sequence[float],
    better: Callable[[float, float], bool],
) -> float:
    """Order flow on one side, matched price by price.

    A price in both views contributes v - v_prev, a new price +v, a vanished
    price -v_prev. The walk stops at the first price either view cannot see: a
    view holding k levels hides everything past its last price, so a level
    pushed out of view is not a cancel. w[r] weights the r-th price walked.
    """

    def visible(v: Sequence[Level], p: float) -> bool:
        return len(v) < k or len(v) == 0 or not better(v[-1][0], p)

    flow = 0.0
    i = j = r = 0
    while i < len(prev) or j < len(curr):
        if j == len(curr) or (i < len(prev) and better(prev[i][0], curr[j][0])):
            p, dv = prev[i][0], -prev[i][1]
            i += 1
        elif i == len(prev) or better(curr[j][0], prev[i][0]):
            p, dv = curr[j][0], curr[j][1]
            j += 1
        else:
            p, dv = curr[j][0], curr[j][1] - prev[i][1]
            i += 1
            j += 1
        if not visible(prev, p) or not visible(curr, p):
            break
        flow += w[r] * dv
        r += 1
    return flow


def bid_flow(prev: Sequence[Level], curr: Sequence[Level], k: int, w: Sequence[float]) -> float:
    return side_flow(prev, curr, k, w, lambda a, b: a > b)


def ask_flow(prev: Sequence[Level], curr: Sequence[Level], k: int, w: Sequence[float]) -> float:
    return side_flow(prev, curr, k, w, lambda a, b: a < b)


def microprice(p_bid: float, q_bid: float, p_ask: float, q_ask: float) -> float:
    """First-order microprice: each side weighted by the opposite queue."""
    d = q_bid + q_ask
    return (p_bid * q_ask + p_ask * q_bid) / d if d > 0.0 else 0.5 * (p_bid + p_ask)


def depth_imbalance(bids: Sequence[Level], asks: Sequence[Level], n: int | None = None) -> float:
    """(V_bid - V_ask) / (V_bid + V_ask) over the best n levels of each view, in [-1, 1]."""
    vb = 0.0
    va = 0.0
    for _, q in bids[:n]:
        vb += q
    for _, q in asks[:n]:
        va += q
    d = vb + va
    return (vb - va) / d if d > 0.0 else 0.0


def ewma_alpha(dt: float, halflife: float) -> float:
    """EWMA weight for an irregular time step with the given half-life."""
    if halflife <= 0.0:
        return 1.0
    return 1.0 - math.exp(-dt * math.log(2.0) / halflife)


def level_weights(levels: int, decay: float) -> list[float]:
    """w_r ∝ decay^r over the 2K prices two K-level views can show; w_0..w_{K-1} sum to 1."""
    w: list[float] = []
    total = 0.0
    x = 1.0
    for r in range(2 * levels):
        w.append(x)
        if r < levels:
            total += x
        x *= decay
    return [v / total for v in w]


def clean_view(levels: Iterable[Sequence[float]], desc: bool) -> list[Level]:
    """A side as the C++ book holds it: finite prices, qty > 0, one entry per price
    (the last one wins, as successive set_bid calls would), sorted best first."""
    book: dict[float, float] = {}
    for p, q in levels:
        p, q = float(p), float(q)
        if not (math.isfinite(p) and math.isfinite(q)):
            continue
        if q <= 0.0:
            book.pop(p, None)
        else:
            book[p] = q
    return sorted(book.items(), reverse=desc)


@dataclass
class FeatureConfig:
    levels: int = 10  # K levels of each side seen by the OFI
    ofi_level_decay: float = 0.7
    ofi_norm_halflife_s: float = 30.0  # EWMA of |OFI| used for normalisation
    vol_halflife_s: float = 60.0  # EWMA of squared microprice log-returns
    imbalance_levels: int = 5


@dataclass
class Features:
    ofi: float = 0.0  # weighted multi-level OFI, base-asset units
    ofi_norm: float = 0.0  # ofi / EWMA(|ofi|), scale-free
    microprice: float = 0.0  # USDT
    imbalance: float = 0.0  # [-1, 1]
    var_rate: float = 0.0  # EWMA of r^2 / dt, (log-return)^2 per second
    sigma: float = 0.0  # microprice * sqrt(var_rate): USDT per sqrt(second)
    ready: bool = False  # false until two valid book states have been seen


@dataclass
class FeatureEngine:
    cfg: FeatureConfig = field(default_factory=FeatureConfig)

    def __post_init__(self) -> None:
        self.w = level_weights(self.cfg.levels, self.cfg.ofi_level_decay)
        self.reset()

    def reset(self) -> None:
        self.f = Features()
        self.prev_bids: list[Level] = []
        self.prev_asks: list[Level] = []
        self.prev_t = 0.0
        self.prev_mp = 0.0
        self.abs_ofi_ewma = 0.0
        self.has_prev = self.has_norm = self.has_var = False

    def break_continuity(self) -> None:
        """The next state does not continue the last (resync, gap, invalid book):
        no OFI or return across the break; the EWMAs keep their history."""
        self.has_prev = False
        self.f.ready = False

    def update(self, bids: Iterable[Sequence[float]], asks: Iterable[Sequence[float]], t_sec: float) -> Features:
        """One book state: the levels of each side (any order, as ares_fe_update takes them).

        Returns a snapshot: later updates do not change an earlier result."""
        cfg, f = self.cfg, self.f
        all_bids = clean_view(bids, desc=True)
        all_asks = clean_view(asks, desc=False)
        if not all_bids or not all_asks or not all_bids[0][0] < all_asks[0][0]:
            self.break_continuity()
            return replace(f)
        cur_bids = all_bids[: cfg.levels]
        cur_asks = all_asks[: cfg.levels]
        (pb, qb), (pa, qa) = cur_bids[0], cur_asks[0]
        mp = microprice(pb, qb, pa, qa)
        f.microprice = mp
        f.imbalance = depth_imbalance(all_bids, all_asks, cfg.imbalance_levels)

        if self.has_prev:
            dt = max(t_sec - self.prev_t, 1e-6)
            ofi = bid_flow(self.prev_bids, cur_bids, cfg.levels, self.w) - ask_flow(
                self.prev_asks, cur_asks, cfg.levels, self.w
            )
            f.ofi = ofi
            a_norm = ewma_alpha(dt, cfg.ofi_norm_halflife_s)
            if self.has_norm:
                self.abs_ofi_ewma = self.abs_ofi_ewma + a_norm * (abs(ofi) - self.abs_ofi_ewma)
            else:
                self.abs_ofi_ewma = abs(ofi)
            self.has_norm = True
            f.ofi_norm = ofi / self.abs_ofi_ewma if self.abs_ofi_ewma > 0.0 else 0.0

            r = math.log(mp / self.prev_mp)
            inst = r * r / dt
            a_vol = ewma_alpha(dt, cfg.vol_halflife_s)
            f.var_rate = f.var_rate + a_vol * (inst - f.var_rate) if self.has_var else inst
            self.has_var = True
            f.sigma = mp * math.sqrt(f.var_rate)
            f.ready = True
        self.prev_bids = cur_bids
        self.prev_asks = cur_asks
        self.prev_t = t_sec
        self.prev_mp = mp
        self.has_prev = True
        return replace(f)
