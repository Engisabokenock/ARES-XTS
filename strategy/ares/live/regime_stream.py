"""The causal regime stream: the regime vector every 100 ms and the health level, from
market data alone. The live runner steps it message by message; the backtest's event
builder (backtest/mm_backtest.py) computes the same rows in one vectorized pass. Both
call the same C++ filter step (ares_rf_*) on the same microprices, so the engine sees
identical vectors at identical times; tests/test_regime_stream.py checks the two
paths agree exactly on random days with gaps, crossed books and resyncs.

Rules (times are exchange milliseconds; dt = 100 ms, stale = 5 000 ms):

    grid        points g = multiples of dt. g is emitted when the first message with
                time > g arrives (so every book message at or before g is applied), in
                the backtest's order: the regime row at g sorts after the book and
                trades at g.
    microprice  of the top of book after the last depth message at or before g.
    stretch     starts at a valid book message (both sides, bid < ask) that follows a
                snapshot (resync), an invalid book, a stale gap or the start; its first
                grid point is ceil(t / dt) dt and carries the stationary distribution;
                every later point is one filter step on x = 1e4 ln(m_g / m_{g-dt}).
                It ends at a snapshot, an invalid (crossed or one-sided) book, a
                disconnect, or at the first grid point more than `stale` after the
                last book message (no regime vector then: the engine's staleness guard
                pulls quotes, as it should).
    health      each filter step feeds the market monitors (adaptive/model_health.py);
                when the active alarms change the ladder is updated, and a new level is
                emitted at that grid point, after its regime vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ares.adaptive.model_health import GREEN, HealthConfig, HealthLadder, MarketHealth, make_filter
from ares.core import engine as E
from ares.models import regime as R
from ares.models.entropy import normalized_entropy

DT_MS = 100
STALE_MS = 5_000


def hmm_from_params(doc: dict[str, Any]) -> R.JumpHMMParams:
    h = doc["hmm"]
    k = len(h["sigma"])
    return R.JumpHMMParams(
        mu=h["mu"],
        sigma=h["sigma"],
        lam=h["lam"],
        mu_j=h["muJ"],
        sigma_j=h["sigJ"],
        A=h["A"],
        pi0=h.get("pi0", [1.0 / k] * k),
        dt=h["dt_s"],
        jump_model=h.get("jump_model", "poisson"),
    )


def microprice(bp: Any, bq: Any, ap: Any, aq: Any) -> Any:
    """Top-of-book microprice. The same expression for floats and arrays (exact IEEE operations)."""
    return (bp * aq + ap * bq) / (bq + aq)


def valid_top(bp: float, bq: float, ap: float, aq: float) -> bool:
    return bool(bp > 0.0 and ap > 0.0 and bq > 0.0 and aq > 0.0 and bp < ap and np.isfinite(bp + bq + ap + aq))


def _ceil_grid(t_ms: int, dt: int) -> int:
    return -(-t_ms // dt) * dt


@dataclass
class RegimeUpdate:
    t_ms: int
    pi: npt.NDArray[np.float64]
    entropy: float
    health: int | None = None  # the new ladder level when it changed at this point
    stats: tuple[float, float, float, float] | None = None  # (x bps, log p, PIT, expected loss); None at a start


class HealthTracker:
    """Market monitors plus the ladder; the ladder is touched only when the alarms change."""

    def __init__(self, params: R.JumpHMMParams, library: E.Library, cfg: HealthConfig, reference: Any):
        self.market = MarketHealth(params, library, cfg, reference)
        self.ladder = HealthLadder()
        self._alarms: dict[str, bool] = {}

    def step(self, t_ms: int, x: float, logpred: float, pit: float, expected: float) -> int | None:
        alarms = self.market.on_step(x, logpred, pit, expected)
        if alarms == self._alarms:
            return None
        self._alarms = alarms
        return self.set_alarms(t_ms, alarms)

    def set_alarms(self, t_ms: int, alarms: dict[str, bool]) -> int | None:
        before = self.ladder.level
        after = self.ladder.update(t_ms, alarms)
        return after if after != before else None

    @property
    def level(self) -> int:
        return self.ladder.level


@dataclass
class RegimeStream:
    """Step-wise (live) form."""

    params_doc: dict[str, Any]
    library: E.Library
    config: dict[str, Any] = field(default_factory=dict)
    dt_ms: int = DT_MS
    stale_ms: int = STALE_MS

    def __post_init__(self) -> None:
        self.hmm = hmm_from_params(self.params_doc)
        self.filter = make_filter(self.hmm, self.library)
        self.stationary = self.hmm.stationary()
        ref = self.params_doc.get("fit", {}).get("health_reference")
        self.health = HealthTracker(self.hmm, self.library, HealthConfig.from_config(self.config), ref)
        self.filter.set_reference(self.health.market.expected_loss)
        self.active = False
        self.g0 = 0
        self.g_next = 0
        self.last_book_ms = 0
        self.m_last = float("nan")
        self.m_prev = float("nan")
        self.pi = self.stationary.copy()
        self.clock_ms = -(2**62)

    @property
    def n_states(self) -> int:
        return int(self.hmm.n_states)

    def advance(self, ts_ms: int) -> list[RegimeUpdate]:
        """Every grid point before ts_ms that is due (call before handling a message at ts_ms)."""
        out: list[RegimeUpdate] = []
        self.clock_ms = max(self.clock_ms, int(ts_ms))
        while self.active and self.g_next < self.clock_ms:
            g = self.g_next
            if g - self.last_book_ms > self.stale_ms:
                self.active = False
                break
            if g == self.g0:
                self.pi = self.stationary.copy()
                self.m_prev = self.m_last
                out.append(RegimeUpdate(g, self.pi.copy(), float(normalized_entropy(self.pi))))
            else:
                r = self.filter.step(self.m_prev, self.m_last)
                self.m_prev = self.m_last
                if r is None:  # cannot happen inside a valid stretch; end it rather than guess
                    self.active = False
                    break
                self.pi, st = r
                x, lp, pit, ex = (float(v) for v in st)
                u = RegimeUpdate(g, self.pi.copy(), float(normalized_entropy(self.pi)), stats=(x, lp, pit, ex))
                u.health = self.health.step(g, x, lp, pit, ex)
                out.append(u)
            self.g_next = g + self.dt_ms
        return out

    def on_book(self, ts_ms: int, top: tuple[float, float, float, float], replace: bool) -> None:
        """The top of book after a depth message at ts_ms (advance(ts_ms) first)."""
        bp, bq, ap, aq = top
        ok = valid_top(bp, bq, ap, aq)
        if replace or not ok:
            self.active = False
        if ok and not self.active:
            self.active = True
            self.g0 = self.g_next = _ceil_grid(int(ts_ms), self.dt_ms)
            self.filter.reset(self.stationary)
        self.last_book_ms = int(ts_ms)
        self.m_last = float(microprice(bp, bq, ap, aq)) if ok else float("nan")

    def on_disconnect(self) -> None:
        self.active = False

    def external_alarm(self, t_ms: int, name: str, active: bool) -> int | None:
        """An alarm from outside the market monitors (the live fill-model check)."""
        return self.health.set_alarms(t_ms, {name: active})

    def resume_health(self, t_ms: int) -> None:
        self.health.ladder.resume(t_ms)


# ---------------------------------------------------------------- offline (vectorized) form


@dataclass
class StreamRows:
    """What the stream emits over a recorded day."""

    t_ms: npt.NDArray[np.int64]  # grid times of regime vectors
    pi: npt.NDArray[np.float64]  # (n, K)
    health_t_ms: npt.NDArray[np.int64]  # times of health level changes
    health_level: npt.NDArray[np.int32]
    stats: npt.NDArray[np.float64]  # (n, 4) per regime vector; NaN at stretch starts


def stream_rows(
    book_ts_ms: npt.NDArray[np.int64],
    replace: npt.NDArray[np.bool_],
    top: npt.NDArray[np.float64],
    last_ms: int,
    params_doc: dict[str, Any],
    library: E.Library,
    config: dict[str, Any] | None = None,
    dt_ms: int = DT_MS,
    stale_ms: int = STALE_MS,
) -> StreamRows:
    """The stream's output for a whole day at once.

    book_ts_ms, replace, top: every depth message in replay order (E.Library.book_tops);
    last_ms: the time of the last market message of any kind (nothing is emitted at or after it).
    """
    hmm = hmm_from_params(params_doc)
    K = hmm.n_states
    stat = hmm.stationary()
    f = make_filter(hmm, library)
    ref = params_doc.get("fit", {}).get("health_reference")
    tracker = HealthTracker(hmm, library, HealthConfig.from_config(config or {}), ref)
    f.set_reference(tracker.market.expected_loss)

    ts = np.asarray(book_ts_ms, dtype=np.int64)
    n = len(ts)
    bp, bq, ap, aq = (top[:, i] for i in range(4)) if n else (np.zeros(0),) * 4
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (bp > 0) & (ap > 0) & (bq > 0) & (aq > 0) & (bp < ap) & np.isfinite(bp + bq + ap + aq)
        m = np.where(ok, microprice(bp, bq, ap, aq), np.nan)
    # First grid point strictly more than `stale` after each message: reaching it ends a stretch.
    g_stale = ((ts + stale_ms) // dt_ms + 1) * dt_ms
    prev_ok = np.concatenate([[False], ok[:-1]])
    stale_gap = np.concatenate([[False], g_stale[:-1] < ts[1:]])
    starts = np.flatnonzero(ok & (replace | ~prev_ok | stale_gap))
    # A stretch runs over consecutive valid messages until the next break.
    brk = np.flatnonzero(~ok | replace | stale_gap)  # messages that end the stretch before them

    t_out: list[np.ndarray] = []
    pi_out: list[np.ndarray] = []
    st_out: list[np.ndarray] = []
    for s in starts:
        nxt = brk[np.searchsorted(brk, s, side="right")] if len(brk) and brk[-1] > s else n
        e = int(nxt)  # messages s .. e-1 belong to the stretch
        bound = min(int(ts[e]) if e < n else int(last_ms), int(g_stale[e - 1]))
        g0 = _ceil_grid(int(ts[s]), dt_ms)
        if g0 >= bound:
            continue
        grid = np.arange(g0, bound, dt_ms, dtype=np.int64)
        idx = np.searchsorted(ts[s:e], grid, side="right") - 1 + s
        mg = m[idx]
        f.reset(stat)
        post, st = f.run(mg)
        k = len(post)
        t_out.append(grid[: k + 1])
        pi_out.append(np.vstack([stat[None, :], post]))
        st_out.append(np.vstack([np.full((1, 4), np.nan), st]))
    if not t_out:
        z = np.zeros(0, np.int64)
        return StreamRows(z, np.zeros((0, K)), z, np.zeros(0, np.int32), np.zeros((0, 4)))
    t_all = np.concatenate(t_out)
    pi_all = np.concatenate(pi_out)
    st_all = np.concatenate(st_out)
    ht: list[int] = []
    hl: list[int] = []
    step = tracker.step
    for i in np.flatnonzero(~np.isnan(st_all[:, 0])).tolist():
        x, lp, pit, ex = st_all[i]
        lvl = step(int(t_all[i]), float(x), float(lp), float(pit), float(ex))
        if lvl is not None:
            ht.append(int(t_all[i]))
            hl.append(lvl)
    return StreamRows(t_all, pi_all, np.asarray(ht, np.int64), np.asarray(hl, np.int32), st_all)


__all__ = [
    "DT_MS",
    "GREEN",
    "STALE_MS",
    "HealthTracker",
    "RegimeStream",
    "RegimeUpdate",
    "StreamRows",
    "hmm_from_params",
    "microprice",
    "stream_rows",
    "valid_top",
]
