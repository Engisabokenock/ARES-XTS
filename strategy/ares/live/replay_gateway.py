"""A mock gateway that replays a recorded day over the wire, the backtest's simulated exchange
answering the orders (live/backtest parity, M7).

It speaks the gateway's side of the wire protocol (docs/contracts/wire.schema.json) to one
engine connection. The market stream is the backtest's own event stream for the day
(backtest/mm_backtest.day_events), so book diffs, trades and their order are exactly what
ares_sim_run sees. Orders from the engine go to an ExchangeSim (ares_xsim_*, the simulator
inside ares_sim_run) with the engine's order ids, at the decision's time; its reports come back
as order_ack / order_reject / fill / cancel_ack messages.

Lockstep. The engine runs in sync mode (live/runner.py): a heartbeat at ts is a clock tick
(grid points before ts are due) and is echoed once everything before it is handled. The
gateway walks the backtest's events in order and, for each, does what ares_sim_run does:

    advance the exchange to t and send the reports due (each with ts = the first millisecond m
    with rel(m) >= the report's time)
    book    -> exchange depth, `snapshot`/`depth`, heartbeat(ts) barrier: the decision's orders
    trade   -> exchange trade, `trade`
    regime  -> heartbeat(ts + 1) barrier: the engine's grid point at ts and its orders
    health  -> covered by the regime barrier at the same ts (the engine emits both together)

Orders received inside a barrier enter the exchange at their own `ts` (the decision time), in
arrival order, before the next event; that is the order ares_sim_run sends them in.

`speed` paces the replay against the wall clock (10 = ten times real time; None = as fast
as the engine answers).
"""

from __future__ import annotations

import contextlib
import math
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ares.core import engine as E
from ares.live import protocol as P
from ares.live.runner import dec, wall_ms

MS = 1_000_000
REJECT_TEXT = {
    E.REJECT_POST_ONLY: "Order would immediately match and take.",
    E.REJECT_RATE_LIMIT: "Too many new orders.",
    E.REJECT_NO_LIQUIDITY: "no liquidity",
}


@dataclass
class _Sent:
    cid: str
    kind: str  # "place" or "market"
    side: int
    qty: float
    filled: float = 0.0


@dataclass
class ReplayStats:
    events: int = 0
    barriers: int = 0
    orders: int = 0
    cancels: int = 0
    reports: int = 0
    fills: int = 0
    wall_s: float = 0.0
    errors: list[str] = field(default_factory=list)


class ReplayGateway:
    def __init__(
        self,
        library: E.Library,
        config: dict[str, Any],
        sim: dict[str, Any],
        events: E.EventArrays,
        speed: float | None = 10.0,
        host: str = "127.0.0.1",
        port: int = 0,
        timeout_s: float = 30.0,
    ):
        self.ex = E.ExchangeSim(library, config, sim)
        self.ev = events
        self.speed = speed
        self.lot = float(config["exchange"]["lot_btc"])
        self.quote = "USDT"
        self.timeout_s = timeout_s
        self.ts0 = int(events.ts_ns[0]) if len(events) else 0
        self.sent: dict[int, _Sent] = {}
        self.stats = ReplayStats()
        self._srv = socket.create_server((host, port))
        self._srv.settimeout(timeout_s)
        self._sock: socket.socket | None = None
        self._buf = b""
        self._thread: threading.Thread | None = None
        self.done = threading.Event()
        self.last_barrier = -1

    @property
    def port(self) -> int:
        return int(self._srv.getsockname()[1])

    # ------------------------------------------------------------ wire

    def _send(self, type_: str, ts_ms: int, **fields: Any) -> None:
        assert self._sock is not None
        self._sock.sendall(P.encode(P.message(type_, ts_ms, wall_ms(), **fields)))

    def _recv(self) -> dict[str, Any]:
        assert self._sock is not None
        while b"\n" not in self._buf:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ConnectionError("engine closed the connection")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return P.decode(line)

    # ------------------------------------------------------------ time

    def rel(self, ts_ns: int) -> float:
        return float(ts_ns - self.ts0) * 1e-9

    def report_ms(self, t_s: float) -> int:
        """The first whole millisecond m with rel(m) >= t_s."""
        m = math.ceil((self.ts0 + t_s * 1e9) / MS)
        while self.rel((m - 1) * MS) >= t_s:
            m -= 1
        while self.rel(m * MS) < t_s:
            m += 1
        return max(0, m)

    # ------------------------------------------------------------ the exchange's answers

    def _deliver(self, t: float) -> None:
        reps = self.ex.deliver(t)
        i = 0
        while i < len(reps):
            r = reps[i]
            nxt = reps[i + 1] if i + 1 < len(reps) else None
            closes_market = nxt is not None and nxt.type == E.REP_MARKET_DONE and nxt.order_id == r.order_id
            s = self.sent.get(int(r.order_id))
            i += 1
            if s is None:
                self.stats.errors.append(f"report for unknown order {r.order_id}")
                continue
            ts = self.report_ms(r.t_s)
            self.stats.reports += 1
            if r.type == E.REP_ACK:
                self._send("order_ack", ts, clientId=s.cid, exchangeId=str(int(r.order_id)), status="NEW")
            elif r.type == E.REP_REJECT:
                self._send("order_reject", ts, clientId=s.cid, reason=REJECT_TEXT.get(r.reject, "rejected"))
                if closes_market:
                    i += 1  # the engine treats a market order's reject as its end
            elif r.type == E.REP_FILL:
                s.filled += r.qty_btc
                final = closes_market if s.kind == "market" else s.filled >= s.qty - 0.5 * self.lot
                qty = dec(r.qty_btc)
                self._send(
                    "fill",
                    ts,
                    clientId=s.cid,
                    qty=qty if s.side > 0 else f"-{qty}",
                    price=dec(r.px_usdt),
                    fee=dec(r.fee_usdt),
                    feeAsset=self.quote,
                    final=bool(final),
                )
                self.stats.fills += 1
                if closes_market:
                    i += 1
            elif r.type == E.REP_CANCELLED:
                self._send("cancel_ack", ts, clientId=s.cid, reason="canceled")
            elif r.type == E.REP_CANCEL_REJECT:
                self._send(
                    "cancel_ack",
                    ts,
                    clientId=s.cid,
                    reason="already closed: filled" if s.filled > 0 else "unknown order",
                )
            elif r.type == E.REP_MARKET_DONE:  # nothing filled and no reject before it
                self._send("cancel_ack", ts, clientId=s.cid, reason="expired: EXPIRED")

    def _order(self, msg: dict[str, Any]) -> None:
        """An engine order into the exchange at its decision time."""
        t = self.rel(int(msg["ts"]) * MS)
        cid = msg["clientId"]
        oid = int(cid.rsplit("-", 1)[1])
        if msg["type"] == "cancel":
            self.ex.send_cancel(t, oid)
            self.stats.cancels += 1
            return
        side = 1 if msg["side"] == "BUY" else -1
        qty = float(msg["qty"])
        self.stats.orders += 1
        if msg["type"] == "place":
            self.sent[oid] = _Sent(cid, "place", side, qty)
            self.ex.send_limit(t, oid, side, float(msg["price"]), qty)
        elif msg["type"] == "market":
            self.sent[oid] = _Sent(cid, "market", side, qty)
            self.ex.send_market(t, oid, side, qty)
        else:
            self.stats.errors.append(f"unexpected order message {msg['type']}")

    def _barrier(self, ts_ms: int) -> None:
        """Heartbeat at ts_ms; every order up to its echo enters the exchange."""
        self._send("heartbeat", ts_ms)
        self.stats.barriers += 1
        self.last_barrier = ts_ms
        while True:
            m = self._recv()
            if m["type"] == "heartbeat":
                if m["ts"] == ts_ms:
                    return
                continue
            if m["type"] in ("place", "cancel", "market"):
                self._order(m)
            elif m["type"] != "reconcile_ack":
                self.stats.errors.append(f"unexpected message {m['type']}")

    # ------------------------------------------------------------ the replay

    def _pace(self, ts_ns: int, start: float) -> None:
        if not self.speed:
            return
        due = start + (ts_ns - self.ts0) * 1e-9 / self.speed
        delay = due - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def replay(self) -> None:
        ev = self.ev
        n = len(ev)
        ts_all, kind, side, px, qty = ev.ts_ns, ev.kind, ev.side, ev.px, ev.qty
        start = time.monotonic()
        t_wall = time.perf_counter()
        i = 0
        while i < n:
            ts = int(ts_all[i])
            ts_ms = ts // MS
            self._pace(ts, start)
            t = self.rel(ts)
            self.ex.advance(t)
            self._deliver(t)
            k = int(kind[i])
            self.stats.events += 1
            if k in (E.EV_BOOK_LEVEL, E.EV_BOOK_CLEAR):
                j = i
                replace = False
                while j < n and ts_all[j] == ts and kind[j] in (E.EV_BOOK_LEVEL, E.EV_BOOK_CLEAR):
                    replace |= bool(kind[j] == E.EV_BOOK_CLEAR)
                    j += 1
                rows = np.flatnonzero(kind[i:j] == E.EV_BOOK_LEVEL) + i
                s = side[rows].astype(np.int32)
                p, q = px[rows].astype(float), qty[rows].astype(float)
                self.ex.on_depth(t, replace, np.ascontiguousarray(s), np.ascontiguousarray(p), np.ascontiguousarray(q))
                bids = [[dec(a), dec(b)] for a, b in zip(p[s == 0], q[s == 0], strict=True)]
                asks = [[dec(a), dec(b)] for a, b in zip(p[s == 1], q[s == 1], strict=True)]
                self._send("snapshot" if replace else "depth", ts_ms, bids=bids, asks=asks)
                self._barrier(ts_ms)
                i = j
            elif k == E.EV_TRADE:
                self.ex.on_trade(t, int(side[i]), float(px[i]), float(qty[i]))
                self._send("trade", ts_ms, price=dec(px[i]), qty=dec(qty[i]), side=int(side[i]))
                i += 1
            elif k == E.EV_REGIME:
                while i < n and ts_all[i] == ts and kind[i] == E.EV_REGIME:
                    i += 1
                self._barrier(ts_ms + 1)
            elif k == E.EV_HEALTH:
                if self.last_barrier != ts_ms + 1:
                    self._barrier(ts_ms + 1)
                i += 1
            else:
                raise ValueError(f"unknown event kind {k}")
        self.stats.wall_s = time.perf_counter() - t_wall

    def serve_one(self) -> None:
        """Accept one engine, reconcile (nothing open), replay the day, close."""
        try:
            sock, _ = self._srv.accept()
            sock.settimeout(self.timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock = sock
            ts = int(self.ev.ts_ns[0]) // MS if len(self.ev) else 0
            self._send("status", ts, connected=True, venue="replay", symbol="BTCUSDT", message="replay")
            self._send("reconcile", ts, reason="engine connected", orders=[], balances=[])
            while True:
                m = self._recv()
                if m["type"] == "reconcile_ack":
                    break
            self.replay()
            if len(self.ev):
                self._barrier(int(self.ev.ts_ns[-1]) // MS)
        except Exception as exc:  # reported to the test through stats
            self.stats.errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            if self._sock is not None:
                with contextlib.suppress(OSError):
                    self._sock.shutdown(socket.SHUT_RDWR)
                self._sock.close()
            self._srv.close()
            self.done.set()

    def start(self) -> ReplayGateway:
        self._thread = threading.Thread(target=self.serve_one, daemon=True)
        self._thread.start()
        return self

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def close(self) -> None:
        self.ex.close()
