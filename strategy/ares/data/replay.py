"""Independent replay of a recording with Binance's documented book sync.

The gateway (gateway/src/market-data/orderBook.ts) syncs live; this module
re-runs the same rules from the file alone, so the clean data never trusts the
gateway's own judgement:

  * buffer depth events until a snapshot arrives; reject a snapshot older than
    the first buffered U; drop buffered events with u <= lastUpdateId
  * once synced, ignore u <= id; U > id + 1 is a gap -> reset and re-buffer
  * a connect/disconnect status resets the book (the gateway does the same)

Every millisecond is accounted for: synced, or lost with a cause
(startup, gap, disconnect, stale, stopped).
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

STALE_MS = 5_000  # synced but no depth event for this long: the book is stale (risk table)
UNDO_EVENTS = 600  # ~60 s of depth events kept to rebuild the book at a checkpoint's update id
CHECKPOINT_LEVELS = 100  # levels per side compared at each checkpoint


class SortedSide:
    """Price -> qty with prices kept sorted ascending for O(K) top-of-book reads."""

    __slots__ = ("qty", "prices")

    def __init__(self) -> None:
        self.qty: dict[float, float] = {}
        self.prices: list[float] = []

    def clear(self) -> None:
        self.qty.clear()
        self.prices.clear()

    def set(self, p: float, q: float) -> float | None:
        """Set a level (q == 0 removes it); returns the previous quantity, None if absent."""
        prev = self.qty.get(p)
        if q == 0.0:
            if prev is not None:
                del self.qty[p]
                del self.prices[bisect_left(self.prices, p)]
        else:
            if prev is None:
                insort(self.prices, p)
            self.qty[p] = q
        return prev

    def load(self, levels) -> None:
        self.clear()
        for p, q in levels:
            q = float(q)
            if q != 0.0:
                self.qty[float(p)] = q
        self.prices = sorted(self.qty)

    def apply(self, levels) -> list[tuple[float, float | None]]:
        return [(fp, self.set(fp, float(q))) for fp, q in ((float(p), q) for p, q in levels)]


@dataclass
class DayData:
    symbol: str = ""
    venue: str = ""
    levels: int = 10
    # One book row per applied depth event (and one per sync), top `levels` per side.
    book_t: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    book_E: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    book_uid: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    bid_px: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    bid_qty: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    ask_px: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    ask_qty: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    crossed: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    # Trades.
    trade_t: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    trade_T: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    trade_id: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    trade_px: np.ndarray = field(default_factory=lambda: np.zeros(0))
    trade_qty: np.ndarray = field(default_factory=lambda: np.zeros(0))
    trade_buyer_maker: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    # Time accounting, ms since epoch.
    first_t: int = 0
    last_t: int = 0
    synced_intervals: list[tuple[int, int]] = field(default_factory=list)
    lost_intervals: list[tuple[int, int, str]] = field(default_factory=list)
    # Events.
    replay_gaps: list[dict] = field(default_factory=list)
    recorder_gaps: list[dict] = field(default_factory=list)
    status_counts: dict[str, int] = field(default_factory=dict)
    n_depth: int = 0
    n_stale_events: int = 0
    n_snapshots: int = 0
    n_snapshots_too_old: int = 0
    n_syncs: int = 0
    checkpoints: list[dict] = field(default_factory=list)
    # Clock: local receive time minus exchange event time, per depth event.
    clock_t: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    clock_offset_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))
    truncated: bool = False

    @property
    def synced_ms(self) -> int:
        return sum(b - a for a, b in self.synced_intervals)


class BookReplayer:
    def __init__(self, levels: int = 10, undo_events: int = UNDO_EVENTS) -> None:
        self.levels = levels
        self.bids = SortedSide()
        self.asks = SortedSide()
        self.synced = False
        self.last_id = 0
        self.buffer: list[dict] = []
        self.first_U: int | None = None
        # (U, u, [(side, price, previous qty)]) per applied event; floor_id is the
        # update id of the oldest state the log can rebuild.
        self.undo: deque = deque(maxlen=undo_events)
        self.floor_id = 0

    def reset(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.synced = False
        self.last_id = 0
        self.buffer = []
        self.first_U = None
        self.undo.clear()
        self.floor_id = 0

    def on_depth(self, rec: dict) -> str:
        if not self.synced:
            if self.first_U is None:
                self.first_U = rec["U"]
            self.buffer.append(rec)
            return "buffered"
        if rec["u"] <= self.last_id:
            return "stale"
        if rec["U"] > self.last_id + 1:
            self.reset()
            self.first_U = rec["U"]
            self.buffer.append(rec)
            return "gap"
        changes = [(0, p, prev) for p, prev in self.bids.apply(rec["b"])]
        changes += [(1, p, prev) for p, prev in self.asks.apply(rec["a"])]
        if len(self.undo) == self.undo.maxlen:
            self.floor_id = self.undo[0][1]
        self.undo.append((rec["U"], rec["u"], changes))
        self.last_id = rec["u"]
        return "applied"

    def on_snapshot(self, rec: dict) -> str:
        if self.first_U is not None and rec["lastUpdateId"] < self.first_U:
            return "too_old"
        self.bids.load(rec["bids"])
        self.asks.load(rec["asks"])
        self.last_id = rec["lastUpdateId"]
        self.undo.clear()
        self.floor_id = self.last_id
        pending = [r for r in self.buffer if r["u"] > self.last_id]
        self.buffer = []
        self.first_U = None
        self.synced = True
        for r in pending:
            if self.on_depth(r) == "gap":
                return "gap"
        return "synced"

    def top(self) -> tuple[list[float], list[float], list[float], list[float]]:
        k = self.levels
        bp = self.bids.prices[-k:][::-1]
        ap = self.asks.prices[:k]
        bq = [self.bids.qty[p] for p in bp]
        aq = [self.asks.qty[p] for p in ap]
        nan = float("nan")
        return (
            bp + [nan] * (k - len(bp)),
            bq + [0.0] * (k - len(bq)),
            ap + [nan] * (k - len(ap)),
            aq + [0.0] * (k - len(aq)),
        )

    def is_crossed(self) -> bool:
        return bool(self.bids.prices and self.asks.prices and self.bids.prices[-1] >= self.asks.prices[0])

    def verify_checkpoint(self, cp: dict, n_levels: int = CHECKPOINT_LEVELS) -> dict:
        """Compare the book as it stood at the checkpoint's update id X with the REST checkpoint.

        Events applied after X are undone from the log. If X falls inside an
        event's range (U <= X < u), the state at X never existed as a whole in
        the stream, so that event is undone too and the levels it touched are
        left out of the comparison on both sides.
        """
        X = cp["lastUpdateId"]
        out = {"t": cp["t"], "lastUpdateId": X, "compared_levels": 0, "excluded_levels": 0, "mismatches": []}
        if not self.synced:
            return {**out, "status": "unverifiable", "reason": "book not synced"}
        overrides: dict[tuple[int, float], float | None] = {}
        excluded: set[tuple[int, float]] = set()
        state_id = self.last_id
        for U, u, changes in reversed(self.undo):
            if u <= X:
                break
            for side, p, prev in reversed(changes):
                overrides[(side, p)] = prev
            if U <= X:
                excluded.update((side, p) for side, p, _ in changes)
            state_id = U - 1
        # Reachable when undoing lands exactly on X, or just below X through a straddling event.
        if state_id > X or (state_id < X and not excluded):
            return {**out, "status": "unverifiable", "reason": f"update id {X} outside the replay window"}

        def rebuilt(side_idx: int, book: SortedSide, desc: bool) -> list[tuple[float, float]]:
            window = n_levels + len(overrides) + len(excluded)
            prices = book.prices[-window:] if desc else book.prices[:window]
            levels = {p: book.qty[p] for p in prices}
            for (s, p), prev in overrides.items():
                if s != side_idx:
                    continue
                if prev is None:
                    levels.pop(p, None)
                else:
                    levels[p] = prev
            keep = sorted((p for p in levels if (side_idx, p) not in excluded), reverse=desc)[:n_levels]
            return [(p, levels[p]) for p in keep]

        def reference(side_idx: int, levels: list, desc: bool) -> list[tuple[float, float]]:
            pairs = [
                (float(p), float(q)) for p, q in levels if float(q) != 0.0 and (side_idx, float(p)) not in excluded
            ]
            return sorted(pairs, reverse=desc)[:n_levels]

        mism = []
        compared = 0
        for side_idx, name, book, desc, ref_levels in (
            (0, "bid", self.bids, True, cp["bids"]),
            (1, "ask", self.asks, False, cp["asks"]),
        ):
            mine, ref = rebuilt(side_idx, book, desc), reference(side_idx, ref_levels, desc)
            compared += len(ref)
            if mine != ref:
                mine_d, ref_d = dict(mine), dict(ref)
                for p in sorted(set(mine_d) | set(ref_d), reverse=desc):
                    if mine_d.get(p) != ref_d.get(p):
                        mism.append({"side": name, "price": p, "replay": mine_d.get(p), "checkpoint": ref_d.get(p)})
        status = "match" if not mism else "mismatch"
        return {
            **out,
            "status": status,
            "compared_levels": compared,
            "excluded_levels": len(excluded),
            "mismatches": mism[:10],
            "n_mismatches": len(mism),
        }


def replay_records(records: Iterable[dict], levels: int = 10, stale_ms: int = STALE_MS) -> DayData:
    day = DayData(levels=levels)
    rp = BookReplayer(levels)
    rows: list[list[float]] = []
    row_t: list[int] = []
    row_E: list[int] = []
    row_uid: list[int] = []
    row_crossed: list[bool] = []
    trades: list[tuple] = []
    clock_t: list[int] = []
    clock_off: list[float] = []

    synced_since: int | None = None
    lost_since: int | None = None
    lost_cause = "startup"
    last_depth_t: int | None = None
    first = True
    pending_cps: list[dict] = []  # checkpoints whose update id the replay has not reached yet

    def check_pending() -> None:
        nonlocal pending_cps
        ready = [cp for cp in pending_cps if cp["lastUpdateId"] <= rp.last_id]
        pending_cps = [cp for cp in pending_cps if cp["lastUpdateId"] > rp.last_id]
        day.checkpoints.extend(rp.verify_checkpoint(cp) for cp in ready)

    def drop_pending(reason: str) -> None:
        nonlocal pending_cps
        day.checkpoints.extend(
            {
                "t": cp["t"],
                "lastUpdateId": cp["lastUpdateId"],
                "status": "unverifiable",
                "reason": reason,
                "compared_levels": 0,
                "mismatches": [],
            }
            for cp in pending_cps
        )
        pending_cps = []

    def emit_row(t: int, E: int) -> None:
        bp, bq, ap, aq = rp.top()
        rows.append(bp + bq + ap + aq)
        row_t.append(t)
        row_E.append(E)
        row_uid.append(rp.last_id)
        row_crossed.append(rp.is_crossed())

    def go_synced(t: int) -> None:
        nonlocal synced_since, lost_since
        if lost_since is not None and t > lost_since:
            day.lost_intervals.append((lost_since, t, lost_cause))
        lost_since = None
        synced_since = t
        day.n_syncs += 1

    def go_unsynced(t: int, cause: str) -> None:
        nonlocal synced_since, lost_since, lost_cause
        if synced_since is not None:
            day.synced_intervals.append((synced_since, t))
            synced_since = None
            lost_since, lost_cause = t, cause
        elif lost_since is None:
            lost_since, lost_cause = t, cause

    for rec in records:
        t = int(rec["t"])
        k = rec["k"]
        if first:
            day.first_t = t
            lost_since, lost_cause = t, "startup"
            first = False
        day.last_t = max(day.last_t, t)
        # Receive times are not monotonic (per-stream latency, clock steps), so time is
        # accounted on the running maximum: intervals never run backwards.
        now = day.last_t

        if k == "depth":
            day.n_depth += 1
            clock_t.append(t)
            clock_off.append(t - rec["E"])
            if rp.synced and last_depth_t is not None and now - last_depth_t > stale_ms:
                # Synced but silent: count the silence as lost, then continue.
                day.synced_intervals.append((synced_since, last_depth_t))
                day.lost_intervals.append((last_depth_t, now, "stale"))
                synced_since = now
            last_depth_t = now
            expected = rp.last_id + 1
            r = rp.on_depth(rec)
            if r == "applied":
                emit_row(t, rec["E"])
                if pending_cps:
                    check_pending()
            elif r == "stale":
                day.n_stale_events += 1
            elif r == "gap":
                day.replay_gaps.append({"t": t, "expected": expected, "got": rec["U"]})
                drop_pending("book reset by a gap before the checkpoint's update id")
                go_unsynced(now, "gap")
        elif k == "checkpoint":
            if rp.synced and rec["lastUpdateId"] > rp.last_id:
                pending_cps.append(rec)
            else:
                day.checkpoints.append(rp.verify_checkpoint(rec))
        elif k == "snapshot":
            day.n_snapshots += 1
            was_synced = rp.synced
            r = rp.on_snapshot(rec)
            if r == "too_old":
                day.n_snapshots_too_old += 1
            elif r == "synced":
                if not was_synced:
                    go_synced(now)
                emit_row(t, -1)
            elif r == "gap":
                day.replay_gaps.append({"t": t, "expected": None, "got": None, "after_snapshot": True})
                drop_pending("book reset by a gap before the checkpoint's update id")
                if was_synced:
                    go_unsynced(now, "gap")
        elif k == "trade":
            trades.append((t, rec["T"], rec["a"], float(rec["p"]), float(rec["q"]), bool(rec["m"])))
        elif k == "gap":
            day.recorder_gaps.append(rec)
        elif k == "status":
            ev = rec["event"]
            day.status_counts[ev] = day.status_counts.get(ev, 0) + 1
            # The gateway resets its book on these; an interval already lost keeps its first cause.
            if ev in ("connect", "disconnect", "start", "stop"):
                if rp.synced:
                    go_unsynced(now, {"stop": "stopped", "start": "startup"}.get(ev, "disconnect"))
                drop_pending(f"book reset by {ev} before the checkpoint's update id")
                rp.reset()
                last_depth_t = None
        elif k == "meta":
            day.symbol = rec.get("symbol", day.symbol)
            day.venue = rec.get("venue", day.venue)

    drop_pending("recording ended before the checkpoint's update id")
    if synced_since is not None:
        day.synced_intervals.append((synced_since, day.last_t))
    elif lost_since is not None and lost_cause == "stopped":
        # A clean stop ends the recording: what follows is not recorded rather than lost.
        # (A restart later the same day closes the interval as real downtime instead.)
        day.last_t = lost_since
    elif lost_since is not None and day.last_t > lost_since:
        day.lost_intervals.append((lost_since, day.last_t, lost_cause))

    k = levels
    arr = np.asarray(rows, dtype=float).reshape(-1, 4 * k)
    day.bid_px, day.bid_qty = arr[:, :k], arr[:, k : 2 * k]
    day.ask_px, day.ask_qty = arr[:, 2 * k : 3 * k], arr[:, 3 * k :]
    day.book_t = np.asarray(row_t, np.int64)
    day.book_E = np.asarray(row_E, np.int64)
    day.book_uid = np.asarray(row_uid, np.int64)
    day.crossed = np.asarray(row_crossed, bool)
    if trades:
        tt = list(zip(*trades, strict=True))
        day.trade_t, day.trade_T, day.trade_id = (np.asarray(x, np.int64) for x in tt[:3])
        day.trade_px, day.trade_qty = np.asarray(tt[3]), np.asarray(tt[4])
        day.trade_buyer_maker = np.asarray(tt[5], bool)
    day.clock_t = np.asarray(clock_t, np.int64)
    day.clock_offset_ms = np.asarray(clock_off, float)
    return day
