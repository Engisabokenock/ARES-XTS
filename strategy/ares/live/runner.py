"""The live loop (M7): gateway messages in, orders out, through the backtest's own C++ Trader.

    gateway --wire (NDJSON over TCP, docs/contracts/wire.schema.json)--> LiveRunner
        LiveRunner --> ares_trader_*   the Trader that ares_sim_run drives (engine/include/ares/trader.hpp)
                   --> RegimeStream    regime vector every 100 ms, health ladder (live/regime_stream.py)
                   --> Shadow          candidate parameters, paper fills in the simulated exchange
                   --> JSON logs       one line per decision with its reason code (data/logs/live/)
                   --> state, metrics  dashboard snapshot and Prometheus text (api/server.py)

Message mapping (each gateway message, in arrival order):

    snapshot, depth  grid points due before ts (see below), then ares_trader_on_depth, the stream's
                     top of book, and one decision (ares_trader_step) -> place / cancel / market
    trade            grid points due, then ares_trader_on_trade (no decision, as in the backtest)
    grid point g     ares_trader_set_regime and a decision at g; if the health level changed at g,
                     ares_trader_set_health and a second decision (the backtest's regime row, then
                     its health row)
    order_ack        quote: ack (once). Market orders are not acked to the engine (the simulator
                     never acks them either); their outcome is their fills.
    order_reject     reject; for a market order also "market done"
    fill             fill (qty > 0, the order's side, fee converted to USDT); a market order's
                     final fill is also "market done"
    cancel_ack       "cancelled" when the order left the book; "cancel rejected" when the gateway
                     says nothing was resting (unknown order, already closed, cancel failed)
    reconcile        reconcile_ack with the orders the engine knows; known orders the exchange no
                     longer holds are cancelled (their missed fills arrive before reconcile)
    heartbeat        liveness. In sync mode (replay tests) a heartbeat at ts is also a clock tick:
                     the grid points before ts are due, and the runner echoes it after handling
                     everything before it, so the replay gateway can run in lockstep.

Order client ids are q-<session>-<id> (quotes) and u-<session>-<id> (unwind market orders); the
engine's order ids are the Trader's 1, 2, 3, ... exactly as in the backtest.

Decisions are made only by the Trader, from the messages above, in their order. A recorded day
replayed through the gateway therefore produces exactly the decisions ares_sim_run produces for
that day (tests/test_live_parity.py).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import queue
import secrets
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from ares.adaptive.online_calibration import FillCalibration, SigmaEstimator, propose
from ares.core import engine as E
from ares.core.params import live_refusal, validate_params
from ares.core.paths import DATA_DIR, REPO_ROOT
from ares.live import protocol as P
from ares.live.regime_stream import RegimeStream, RegimeUpdate

MS = 1_000_000
LOG_DIR = DATA_DIR / "logs" / "live"
DASHBOARD_DIST = REPO_ROOT / "dashboard" / "dist"  # `npm run build` in dashboard/; served when present
SIDE_NAME = {1: "BUY", -1: "SELL"}
SIDE_INT = {"BUY": 1, "SELL": -1}
# cancel_ack reasons that mean "nothing was cancelled" (gateway/src/orders/quoteExecutor.ts).
CANCEL_REJECT_PREFIXES = ("unknown order", "already closed", "cancel failed")
CLOSED_KEEP = 4096  # closed orders still resolvable for late reports


def dec(x: float) -> str:
    """A float as the wire's decimal string: shortest round-trip digits, never an exponent."""
    return str(np.format_float_positional(float(x), unique=True, trim="-"))


def _levels(rows: list[list[str]]) -> tuple[np.ndarray, np.ndarray]:
    px = np.fromiter((float(r[0]) for r in rows), float, len(rows))
    qty = np.fromiter((float(r[1]) for r in rows), float, len(rows))
    return px, qty


def wall_ms() -> int:
    return int(time.time() * 1000)


class LiveRefused(RuntimeError):
    """The parameter file may not be used live (live_refusal)."""


# ---------------------------------------------------------------- logs and metrics


class JsonLog:
    """One JSON object per line, one file per UTC day of the record's time; bounded buffering."""

    def __init__(self, directory: Path | None, suffix: str = "", flush_lines: int = 256, flush_s: float = 1.0):
        self.dir = directory
        self.suffix = suffix
        self.flush_lines, self.flush_s = flush_lines, flush_s
        self._day = ""
        self._f: TextIO | None = None
        self._pending = 0
        self._last_flush = time.monotonic()
        self.lines = 0

    def write(self, ts_ms: int, record: dict[str, Any]) -> None:
        self.lines += 1
        if self.dir is None:
            return
        day = datetime.fromtimestamp(ts_ms / 1000, UTC).strftime("%Y-%m-%d")
        if day != self._day or self._f is None:
            self.close()
            self.dir.mkdir(parents=True, exist_ok=True)
            # Held open across writes (one file per UTC day) until close(): no context manager.
            path = self.dir / f"{day}{self.suffix}.jsonl"
            self._f = open(path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115
            self._day = day
        self._f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        self._pending += 1
        now = time.monotonic()
        if self._pending >= self.flush_lines or now - self._last_flush >= self.flush_s:
            self.flush()

    def flush(self) -> None:
        if self._f is not None:
            self._f.flush()
        self._pending = 0
        self._last_flush = time.monotonic()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


LATENCY_BUCKETS_US = (50, 100, 250, 500, 1000, 2500, 5000, 10000, 50000)


@dataclass
class Metrics:
    """Counters and a handling-latency histogram; Prometheus text exposition."""

    counters: dict[str, int] = field(default_factory=dict)
    latency: list[int] = field(default_factory=lambda: [0] * (len(LATENCY_BUCKETS_US) + 1))
    latency_sum_us: float = 0.0

    def inc(self, name: str, n: int = 1) -> None:
        self.counters[name] = self.counters.get(name, 0) + n

    def observe_us(self, us: float) -> None:
        i = 0
        while i < len(LATENCY_BUCKETS_US) and us > LATENCY_BUCKETS_US[i]:
            i += 1
        self.latency[i] += 1
        self.latency_sum_us += us

    def prometheus(self, gauges: dict[str, float]) -> str:
        out = []
        for k in sorted(self.counters):
            out += [f"# TYPE ares_{k}_total counter", f"ares_{k}_total {self.counters[k]}"]
        for k in sorted(gauges):
            v = gauges[k]
            out += [f"# TYPE ares_{k} gauge", f"ares_{k} {v:.10g}" if math.isfinite(v) else f"ares_{k} NaN"]
        out.append("# TYPE ares_handle_latency_us histogram")
        acc = 0
        for b, c in zip(LATENCY_BUCKETS_US, self.latency, strict=False):
            acc += c
            out.append(f'ares_handle_latency_us_bucket{{le="{b}"}} {acc}')
        acc += self.latency[-1]
        out.append(f'ares_handle_latency_us_bucket{{le="+Inf"}} {acc}')
        out.append(f"ares_handle_latency_us_sum {self.latency_sum_us:.1f}")
        out.append(f"ares_handle_latency_us_count {acc}")
        return "\n".join(out) + "\n"


# Order-plan flags that keep decided quotes (one side or both) off the book; the others
# ("kept", "awaiting_ack", "post_only_clamp", "exposure_cap") still leave orders working.
BLOCKING_PLAN_FLAGS = ("stale", "cancel_all", "fee_floor", "min_size")


def quote_reason(r: Any) -> str:
    """The decision's reason name; when it decided to quote but the order plan kept quotes off
    the book, the flags why: "quote (min_size)" when amber's halved size falls under the venue
    minimum, say. (Other reasons pull every quote anyway, so their flags add nothing.)"""
    name = E.REASON_NAMES[r.reason] if 0 <= r.reason < len(E.REASON_NAMES) else str(r.reason)
    if r.reason != 0:
        return name
    held = [n for b, n in E.PLAN_FLAG_NAMES.items() if r.plan_flags & b and n in BLOCKING_PLAN_FLAGS]
    return f"{name} ({', '.join(held)})" if held else name


def decision_json(res: E.StepResult, cause: str, extra: dict[str, Any]) -> dict[str, Any]:
    r = res.record
    flags = [n for b, n in E.PLAN_FLAG_NAMES.items() if r.plan_flags & b]
    acts = []
    for a in res.actions:
        d: dict[str, Any] = {"type": E.ACTION_NAMES[a.type], "id": int(a.order_id)}
        if a.type != E.ACT_CANCEL:
            d["side"] = SIDE_NAME.get(int(a.side), "?")
            d["qty"] = a.qty_btc
            if a.type == E.ACT_PLACE:
                d["px"] = a.px_usdt
        acts.append(d)
    out = {
        "kind": "decision",
        "ts_ms": int(r.ts_ns // MS),
        "cause": cause,
        "reason": E.REASON_NAMES[r.reason] if 0 <= r.reason < len(E.REASON_NAMES) else str(r.reason),
        "reason_code": int(r.reason),
        "quote_flags": int(r.quote_flags),
        "plan_flags": flags,
        "bid": [r.bid_px_usdt, r.bid_qty_btc],
        "ask": [r.ask_px_usdt, r.ask_qty_btc],
        "risk_state": E.RISK_STATE_NAMES[r.risk_state] if 0 <= r.risk_state < 3 else str(r.risk_state),
        "rate_limited": int(r.n_risk_rejected),
        "actions": acts,
    }
    if r.n_market or r.market_cause:
        out["market"] = {
            "side": SIDE_NAME.get(int(r.market_side), "none"),
            "qty": r.market_qty_btc,
            "cause": E.MARKET_CAUSE_NAMES[r.market_cause] if 0 <= r.market_cause < 4 else str(r.market_cause),
        }
    out.update(extra)
    return out


# ---------------------------------------------------------------- shadow: candidate parameters on paper


class Shadow:
    """A second Trader with candidate parameters, filled by the simulated exchange (paper).

    It sees the same market messages as the live Trader and runs the backtest's loop on them as
    they arrive (reports due, the event, a decision), so its log is what the candidate would have
    done live. Nothing it decides reaches the gateway.
    """

    def __init__(
        self, library: E.Library, config: dict[str, Any], sim: dict[str, Any], params: dict[str, Any], log: JsonLog
    ):
        validate_params(params)
        self.params = params
        self.version = str(params["version"])
        self.trader = E.Trader(library, config, float(sim["decision_interval_ms"]), bool(sim["flatten_on_kill"]))
        self.trader.load_params(params)
        self.ex = E.ExchangeSim(library, config, sim)
        self.stream = RegimeStream(params, library, config, dt_ms=_dt_ms(params))
        self.log = log
        self.ts0: int | None = None
        self.decisions = 0
        self.fills = 0

    def _rel(self, ts_ms: int) -> float:
        assert self.ts0 is not None
        return float(ts_ms * MS - self.ts0) * 1e-9

    def _due(self, ts_ms: int) -> None:
        if self.ts0 is None:
            self.ts0 = ts_ms * MS
            self.trader.set_origin(self.ts0)
        for u in self.stream.advance(ts_ms):
            self._reports(u.t_ms)
            self.trader.set_regime(u.pi, u.entropy)
            self._decide(u.t_ms)
            if u.health is not None:
                self.trader.set_health(u.health)
                self._decide(u.t_ms)
        self._reports(ts_ms)

    def _reports(self, ts_ms: int) -> None:
        t = self._rel(ts_ms)
        self.ex.advance(t)
        for r in self.ex.deliver(t):
            self.trader.report(r.type, r.order_id, r.side, r.px_usdt, r.qty_btc, r.fee_usdt)
            self.fills += r.type == E.REP_FILL

    def _decide(self, ts_ms: int) -> None:
        res = self.trader.step(ts_ms * MS)
        if res is None:
            return
        self.decisions += 1
        t = self._rel(ts_ms)
        for a in res.actions:
            if a.type == E.ACT_CANCEL:
                self.ex.send_cancel(t, a.order_id)
            elif a.type == E.ACT_PLACE:
                self.ex.send_limit(t, a.order_id, a.side, a.px_usdt, a.qty_btc)
            else:
                self.ex.send_market(t, a.order_id, a.side, a.qty_btc)
        self.log.write(ts_ms, decision_json(res, "shadow", {"shadow": self.version}))

    def on_depth(
        self, ts_ms: int, replace: bool, bp: np.ndarray, bq: np.ndarray, ap: np.ndarray, aq: np.ndarray
    ) -> None:
        self._due(ts_ms)
        side = np.concatenate([np.zeros(len(bp), np.int32), np.ones(len(ap), np.int32)])
        self.ex.on_depth(self._rel(ts_ms), replace, side, np.concatenate([bp, ap]), np.concatenate([bq, aq]))
        self.trader.on_depth(ts_ms * MS, bp, bq, ap, aq, replace)
        b = self.trader.book()
        self.stream.on_book(ts_ms, (b[0], b[1], b[2], b[3]), replace)
        self._decide(ts_ms)

    def on_trade(self, ts_ms: int, px: float, qty: float, side: int) -> None:
        self._due(ts_ms)
        self.ex.on_trade(self._rel(ts_ms), side, px, qty)
        self.trader.on_trade(ts_ms * MS, px, qty, side)

    def summary(self) -> dict[str, Any]:
        a = self.ex.account()
        mid = a["mid_usdt"]
        return {
            "params_version": self.version,
            "decisions": self.decisions,
            "fills": self.fills,
            "inventory_btc": a["inventory_btc"],
            "equity_usdt": a["cash_usdt"] + a["inventory_btc"] * mid if mid > 0 else a["cash_usdt"],
        }

    def close(self) -> None:
        self.trader.close()
        self.ex.close()


def _dt_ms(params: dict[str, Any]) -> int:
    return int(round(float(params["hmm"]["dt_s"]) * 1000))


# ---------------------------------------------------------------- the runner


@dataclass
class RunnerSettings:
    session: str = field(default_factory=lambda: secrets.token_hex(4))
    sync: bool = False  # replay lockstep: heartbeats are clock ticks and are echoed
    heartbeat_s: float = 1.0
    missed_heartbeats: int = 3
    fill_check: bool = True
    log_dir: Path | None = LOG_DIR
    proposals_dir: Path | None = None  # None: proposals are not written
    capture: bool = False  # keep every decision record in memory (parity tests)
    state_hz: float = 10.0


@dataclass
class _Order:
    oid: int
    kind: str  # "q" quote, "u" unwind market order
    side: int  # +1 buy, -1 sell
    px: float
    qty: float
    acked: bool = False
    done: bool = False
    filled: float = 0.0
    reconciled_away: bool = False


class LiveRunner:
    """Gateway messages -> the Trader -> orders. Single-threaded: handle() runs on the loop thread;
    kill/resume/reload from other threads (the dashboard) are queued and run there too."""

    def __init__(
        self,
        library: E.Library,
        config: dict[str, Any],
        params: dict[str, Any],
        sim: dict[str, Any],
        settings: RunnerSettings | None = None,
        shadow_params: dict[str, Any] | None = None,
    ):
        self.lib = library
        self.config = config
        self.sim = sim
        self.s = settings or RunnerSettings()
        if not 1 <= len(self.s.session) <= 12 or not self.s.session.replace("_", "").isalnum():
            raise ValueError("session must be 1 to 12 letters, digits or underscores")
        validate_params(params)
        why = live_refusal(params, config)
        if why:
            raise LiveRefused(why)
        self.params = params
        self.trader = E.Trader(library, config, float(sim["decision_interval_ms"]), bool(sim["flatten_on_kill"]))
        self.trader.load_params(params)
        self.stream = RegimeStream(params, library, config, dt_ms=_dt_ms(params))
        self.log = JsonLog(self.s.log_dir)
        self.shadow = (
            Shadow(library, config, sim, shadow_params, JsonLog(self.s.log_dir, ".shadow"))
            if shadow_params is not None
            else None
        )
        self.metrics = Metrics()
        self.quote_asset, self.base_asset = _assets(config)
        self.health = E.HEALTH_GREEN
        self.pi = self.stream.stationary.copy()
        self.entropy = 1.0
        self.clock_ms = 0  # latest exchange time seen
        self.orders: dict[str, _Order] = {}
        self.closed: OrderedDict[str, _Order] = OrderedDict()
        self.records: list[bytes] = []
        self.actions: list[bytes] = []
        self.last: dict[str, Any] = {}
        self.out: list[dict[str, Any]] = []
        self.commands: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.alarm_log: list[tuple[int, str, bool]] = []
        self._state: dict[str, Any] = {}
        self._state_at = 0.0
        self._lock = threading.Lock()
        self._fill_init(params)
        self._publish(force=True)

    # ------------------------------------------------------------ outgoing

    def _emit(self, type_: str, ts_ms: int, **fields: Any) -> None:
        self.out.append(P.message(type_, max(0, ts_ms), wall_ms(), **fields))
        self.metrics.inc(f"sent_{type_}")

    def _register(self, cid: str, o: _Order) -> None:
        self.orders[cid] = o

    def _close(self, cid: str) -> None:
        o = self.orders.pop(cid, None)
        if o is None:
            return
        self.closed[cid] = o
        while len(self.closed) > CLOSED_KEEP:
            self.closed.popitem(last=False)

    def _cid_of(self, oid: int) -> str | None:
        for prefix in ("q", "u"):
            cid = f"{prefix}-{self.s.session}-{oid}"
            if cid in self.orders or cid in self.closed:
                return cid
        return None

    def _send_actions(self, ts_ms: int, res: E.StepResult) -> None:
        for a in res.actions:
            oid = int(a.order_id)
            if a.type == E.ACT_CANCEL:
                cid = self._cid_of(oid)
                if cid is None:
                    self.metrics.inc("cancel_unknown_id")
                    continue
                self._emit("cancel", ts_ms, clientId=cid)
            elif a.type == E.ACT_PLACE:
                cid = f"q-{self.s.session}-{oid}"
                self._register(cid, _Order(oid, "q", int(a.side), a.px_usdt, a.qty_btc))
                self._emit(
                    "place",
                    ts_ms,
                    clientId=cid,
                    side=SIDE_NAME[int(a.side)],
                    price=dec(a.px_usdt),
                    qty=dec(a.qty_btc),
                    postOnly=True,
                )
            else:
                cid = f"u-{self.s.session}-{oid}"
                self._register(cid, _Order(oid, "u", int(a.side), 0.0, a.qty_btc))
                self._emit("market", ts_ms, clientId=cid, side=SIDE_NAME[int(a.side)], qty=dec(a.qty_btc))

    # ------------------------------------------------------------ decisions

    def _step(self, ts_ms: int, cause: str) -> None:
        res = self.trader.step(ts_ms * MS)
        if res is None:
            return
        self.metrics.inc("decisions")
        if self.s.capture:
            self.records.append(bytes(res.record))
            self.actions.extend(bytes(a) for a in res.actions)
        self._send_actions(ts_ms, res)
        r = res.record
        self.last = {
            "bid_usdt": r.bid_px_usdt if r.bid_qty_btc > 0 else None,
            "bid_btc": r.bid_qty_btc,
            "ask_usdt": r.ask_px_usdt if r.ask_qty_btc > 0 else None,
            "ask_btc": r.ask_qty_btc,
            "reason": quote_reason(r),
        }
        self.log.write(ts_ms, decision_json(res, cause, {"health": E.HEALTH_NAMES[self.health]}))

    def _set_health(self, level: int, ts_ms: int, why: str) -> None:
        if level == self.health:
            return
        self.log.write(
            ts_ms,
            {
                "kind": "health",
                "ts_ms": ts_ms,
                "from": E.HEALTH_NAMES[self.health],
                "to": E.HEALTH_NAMES[level],
                "why": why,
                "alarms": self.stream.health.ladder.active(),
            },
        )
        self.health = level
        self.trader.set_health(level)
        self.metrics.inc(f"health_{E.HEALTH_NAMES[level]}")
        self._step(ts_ms, "health")

    def _due(self, ts_ms: int) -> None:
        """Every grid point before ts_ms: regime vector, decision, health change, decision."""
        for u in self.stream.advance(ts_ms):
            self._on_grid(u)

    def _on_grid(self, u: RegimeUpdate) -> None:
        self.pi, self.entropy = u.pi, u.entropy
        self.trader.set_regime(u.pi, u.entropy)
        self._step(u.t_ms, "regime")
        if u.health is not None:
            self._set_health(u.health, u.t_ms, "market monitors")
        if u.stats is not None:
            self.sigma_est.observe(u.stats[0], u.pi)
        self._fill_observe(u.t_ms)

    # ------------------------------------------------------------ the live fill-model check

    def _fill_init(self, params: dict[str, Any]) -> None:
        f = params["fills"]
        self.fillcal = FillCalibration(list(f["k"]), list(f["A"]), float(self.config["exchange"]["tick_usdt"]))
        self.sigma_est = SigmaEstimator(len(f["k"]), float(params["hmm"]["dt_s"]))
        self._quoted: dict[int, float] = {}  # side -> distance from the mid at the last grid point
        self._filled_sides: set[int] = set()
        self._fill_alarm = False

    def _fill_observe(self, t_ms: int) -> None:
        if not self.s.fill_check:
            return
        dt = self.stream.dt_ms / 1000.0
        for side, delta in self._quoted.items():
            self.fillcal.observe(delta, self.pi, dt, side in self._filled_sides)
        self._filled_sides.clear()
        b = self.trader.book()
        mid = 0.5 * (b[0] + b[2]) if b[0] > 0 and b[2] > 0 else 0.0
        self._quoted = {}
        if mid > 0:
            for o in self.trader.orders():
                if o.state == 1:  # live on the book
                    self._quoted[int(o.side)] = abs(o.px_usdt - mid)
        alarm = self.fillcal.alarm
        if alarm != self._fill_alarm:
            self._fill_alarm = alarm
            self.alarm_log.append((t_ms, "fill_brier", alarm))
            lvl = self.stream.external_alarm(t_ms, "fill_brier", alarm)
            if lvl is not None:
                self._set_health(lvl, t_ms, "fill model check")
        if self.stream.health.ladder.refit_queued and self.s.proposals_dir is not None:
            self._propose(t_ms)

    def _propose(self, t_ms: int) -> None:
        self.stream.health.ladder.refit_queued = False
        try:
            path = propose(
                self.params,
                self.sigma_est.sigma(),
                self.fillcal.estimate_k_A(),
                f"health {E.HEALTH_NAMES[self.health]} at {t_ms}",
                self.s.proposals_dir,
            )
        except Exception as exc:  # a proposal must never stop the loop
            self.log.write(t_ms, {"kind": "proposal_failed", "ts_ms": t_ms, "error": str(exc)[:300]})
            return
        self.metrics.inc("proposals")
        self.log.write(t_ms, {"kind": "proposal", "ts_ms": t_ms, "path": str(path)})

    # ------------------------------------------------------------ gateway messages

    def handle(self, msg: dict[str, Any]) -> list[dict[str, Any]]:
        """Handle one gateway message; returns the messages to send, in order."""
        t0 = time.perf_counter()
        self.out = []
        self.metrics.inc(f"recv_{msg['type']}")
        h = getattr(self, f"_on_{msg['type']}", None)
        if h is None:
            self.metrics.inc("ignored")
        else:
            h(msg)
        self.metrics.observe_us((time.perf_counter() - t0) * 1e6)
        out, self.out = self.out, []
        return out

    def _on_status(self, msg: dict[str, Any]) -> None:
        if not msg["connected"]:
            self.stream.on_disconnect()
        self.log.write(
            max(self.clock_ms, msg["ts"]),
            {"kind": "status", "ts_ms": msg["ts"], "connected": msg["connected"], "message": msg["message"]},
        )

    def _market_clock(self, ts: int) -> None:
        if ts < self.clock_ms:
            self.metrics.inc("market_out_of_order")
        self.clock_ms = max(self.clock_ms, ts)

    def _on_snapshot(self, msg: dict[str, Any]) -> None:
        self._book(msg, True)

    def _on_depth(self, msg: dict[str, Any]) -> None:
        self._book(msg, False)

    def _book(self, msg: dict[str, Any], replace: bool) -> None:
        ts = int(msg["ts"])
        self._market_clock(ts)
        self._due(ts)
        bp, bq = _levels(msg["bids"])
        ap, aq = _levels(msg["asks"])
        if self.shadow is not None:
            self.shadow.on_depth(ts, replace, bp, bq, ap, aq)
        self.trader.on_depth(ts * MS, bp, bq, ap, aq, replace)
        b = self.trader.book()
        self.stream.on_book(ts, (b[0], b[1], b[2], b[3]), replace)
        self._step(ts, "book")

    def _on_trade(self, msg: dict[str, Any]) -> None:
        ts = int(msg["ts"])
        self._market_clock(ts)
        self._due(ts)
        px, qty, side = float(msg["price"]), float(msg["qty"]), int(msg["side"])
        if self.shadow is not None:
            self.shadow.on_trade(ts, px, qty, side)
        self.trader.on_trade(ts * MS, px, qty, side)

    def _on_heartbeat(self, msg: dict[str, Any]) -> None:
        if self.s.sync:
            ts = int(msg["ts"])
            self.clock_ms = max(self.clock_ms, ts)
            self._due(ts)
            self._emit("heartbeat", ts)

    def _order(self, cid: str) -> _Order | None:
        o = self.orders.get(cid) or self.closed.get(cid)
        if o is None:
            self.metrics.inc("report_unknown_order")
        return o

    def _report(self, type_: int, o: _Order, px: float = 0.0, qty: float = 0.0, fee: float = 0.0) -> None:
        self.trader.report(type_, o.oid, o.side, px, qty, fee)

    def _market_done(self, cid: str, o: _Order) -> None:
        if not o.done:
            o.done = True
            self.trader.report(E.REP_MARKET_DONE, o.oid, o.side)
            self._close(cid)

    def _on_order_ack(self, msg: dict[str, Any]) -> None:
        cid = msg["clientId"]
        o = self._order(cid)
        if o is None:
            return
        if o.reconciled_away:  # it rests after all: nobody is tracking it, so take it off the book
            self._emit("cancel", self.clock_ms, clientId=cid)
            self.metrics.inc("late_ack_cancelled")
            return
        if o.kind == "q" and not o.acked:
            o.acked = True
            self._report(E.REP_ACK, o)

    def _on_order_reject(self, msg: dict[str, Any]) -> None:
        cid = msg["clientId"]
        o = self._order(cid)
        if o is None:
            return
        self.metrics.inc("rejects")
        self._report(E.REP_REJECT, o)
        self.log.write(self.clock_ms, {"kind": "reject", "ts_ms": msg["ts"], "clientId": cid, "reason": msg["reason"]})
        if o.kind == "u":
            self._market_done(cid, o)
        else:
            o.done = True
            self._close(cid)

    def _fee_usdt(self, fee: float, asset: str, px: float, qty: float) -> float:
        if fee == 0.0 or asset == self.quote_asset:
            return fee
        if asset == self.base_asset:
            return fee * px
        # Another asset (BNB discount): its price is not on this feed; charge the configured rate.
        self.metrics.inc("fee_estimated")
        rate = float(self.config["exchange"]["maker_fee_rate" if fee >= 0 else "taker_fee_rate"])
        return rate * px * qty

    def _on_fill(self, msg: dict[str, Any]) -> None:
        cid = msg["clientId"]
        o = self._order(cid)
        if o is None:
            return
        qty = abs(float(msg["qty"]))
        px = float(msg["price"])
        fee = self._fee_usdt(float(msg["fee"]), msg["feeAsset"], px, qty)
        o.filled += qty
        self.metrics.inc("fills")
        self._report(E.REP_FILL, o, px, qty, fee)
        if o.kind == "q":
            self._filled_sides.add(o.side)
        p = self.trader.portfolio()
        self.log.write(
            self.clock_ms,
            {
                "kind": "fill",
                "ts_ms": msg["ts"],
                "clientId": cid,
                "side": SIDE_NAME[o.side],
                "px": px,
                "qty": qty,
                "fee_usdt": fee,
                "inventory_btc": p.inventory_btc,
                "final": msg["final"],
            },
        )
        if msg["final"]:
            if o.kind == "u":
                self._market_done(cid, o)
            else:
                o.done = True
                self._close(cid)

    def _on_cancel_ack(self, msg: dict[str, Any]) -> None:
        cid = msg["clientId"]
        o = self._order(cid)
        if o is None:
            return
        if o.kind == "u":  # a market order that expired with part (or none) of its size
            self._market_done(cid, o)
            return
        reason = str(msg["reason"])
        if reason.startswith(CANCEL_REJECT_PREFIXES):
            self._report(E.REP_CANCEL_REJECT, o)
        else:
            self._report(E.REP_CANCELLED, o)
            o.done = True
            self._close(cid)

    def _on_reconcile(self, msg: dict[str, Any]) -> None:
        resting = {o["clientId"] for o in msg["orders"]}
        keep = sorted(cid for cid in resting if cid in self.orders and self.orders[cid].kind == "q")
        gone = 0
        for cid, o in list(self.orders.items()):
            if cid in resting:
                continue
            gone += 1
            o.reconciled_away = True
            if o.kind == "u":
                self._market_done(cid, o)
            else:
                self._report(E.REP_CANCELLED, o)
                o.done = True
                self._close(cid)
        self.metrics.inc("reconciles")
        self.log.write(
            max(self.clock_ms, msg["ts"]),
            {
                "kind": "reconcile",
                "ts_ms": msg["ts"],
                "reason": msg["reason"],
                "open": len(resting),
                "kept": keep,
                "gone": gone,
                "balances": msg["balances"],
            },
        )
        self._emit("reconcile_ack", self.clock_ms or int(msg["ts"]), keep=keep)

    # ------------------------------------------------------------ operator commands (any thread)

    def kill(self, reason: str = "dashboard") -> None:
        self.commands.put(("kill", reason))

    def resume(self) -> None:
        self.commands.put(("resume", None))

    def reload(self, params: dict[str, Any]) -> None:
        self.commands.put(("reload", params))

    def set_alarm(self, name: str, active: bool) -> None:
        """Raise or clear a health alarm by hand (drills, and the integration test's health red)."""
        self.commands.put(("alarm", (name, bool(active))))

    def run_commands(self) -> list[dict[str, Any]]:
        """Run queued commands on the loop thread; returns the messages to send."""
        self.out = []
        while True:
            try:
                cmd, arg = self.commands.get_nowait()
            except queue.Empty:
                break
            t = self.clock_ms
            if cmd == "kill":
                self.trader.kill(1)
                self.metrics.inc("kills")
                self.log.write(t or wall_ms(), {"kind": "kill", "ts_ms": t, "reason": str(arg)[:200]})
                if t:
                    self._step(t, "kill")
            elif cmd == "resume":
                self.trader.resume()
                self.stream.resume_health(t)
                self.log.write(t or wall_ms(), {"kind": "resume", "ts_ms": t})
                self._set_health(self.stream.health.level, t, "operator resume")
                if t:
                    self._step(t, "resume")
            elif cmd == "reload":
                self._reload(arg)
            elif cmd == "alarm":
                name, active = arg
                self.alarm_log.append((t, name, active))
                lvl = self.stream.external_alarm(t, name, active)
                if lvl is not None:
                    self._set_health(lvl, t, f"operator alarm {name}={active}")
        self._publish(force=True)
        out, self.out = self.out, []
        return out

    def _reload(self, doc: dict[str, Any]) -> None:
        t = self.clock_ms or wall_ms()
        try:
            validate_params(doc)
            why = live_refusal(doc, self.config)
            if why:
                raise LiveRefused(why)
            self.trader.load_params(doc)  # atomic: on error the old file stays in force
        except Exception as exc:
            self.metrics.inc("reload_refused")
            self.log.write(
                t, {"kind": "reload_refused", "ts_ms": t, "version": doc.get("version"), "error": str(exc)[:300]}
            )
            return
        if doc["hmm"] != self.params["hmm"] or doc.get("fit") != self.params.get("fit"):
            ladder = self.stream.health.ladder
            self.stream = RegimeStream(doc, self.lib, self.config, dt_ms=_dt_ms(doc))
            self.stream.health.ladder = ladder  # a latched stop survives a reload
        self.params = doc
        self._fill_init(doc)
        self.metrics.inc("reloads")
        self.log.write(t, {"kind": "reload", "ts_ms": t, "version": doc["version"]})

    # ------------------------------------------------------------ state for the dashboard

    def _publish(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._state_at < 1.0 / self.s.state_hz:
            return
        self._state_at = now
        st = self._build_state()
        with self._lock:
            self._state = st

    def state(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def _build_state(self) -> dict[str, Any]:
        b = self.trader.book()
        p = self.trader.portfolio()
        risk = self.params["risk"]
        labels = self.params["hmm"].get("labels")
        regime: dict[str, Any] = {
            "pi": [float(min(1.0, max(0.0, v))) for v in self.pi],
            "entropy": float(min(1.0, max(0.0, self.entropy))),
        }
        if labels and len(labels) == len(self.pi):
            regime["labels"] = list(labels)
        last = self.last or {"bid_usdt": None, "bid_btc": 0.0, "ask_usdt": None, "ask_btc": 0.0, "reason": "none"}
        ladder = self.stream.health.ladder
        c = self.metrics.counters
        return {
            "v": 3,
            "ts_ms": int(self.clock_ms),
            "symbol": str(self.config["symbol"]),
            "book": {"bid_usdt": b[0] or None, "ask_usdt": b[2] or None, "microprice_usdt": b[4] or None},
            "quotes": dict(last),
            "inventory_btc": p.inventory_btc,
            "pnl": {
                "realized_usdt": p.realized_pnl_usdt,
                "unrealized_usdt": p.unrealized_pnl_usdt,
                "fees_usdt": p.fees_usdt,
                "equity_usdt": p.equity_usdt,
                "drawdown": float(min(1.0, max(0.0, p.drawdown))),
            },
            "regime": regime,
            "health": E.HEALTH_NAMES[self.health],
            "risk_state": E.RISK_STATE_NAMES[p.risk_state] if 0 <= p.risk_state < 3 else "killed",
            "limits": {
                "q_max_btc": risk["q_max"],
                "max_notional_usdt": risk["max_notional"],
                "daily_loss_usdt": risk["daily_loss"],
                "max_drawdown": risk["max_drawdown"],
            },
            "params_version": str(self.params["version"]),
            "alarms": {k: bool(v) for k, v in ladder.alarms.items()},
            "reds_today": int(ladder.reds_today(self.clock_ms)),
            "orders": [
                {"side": SIDE_NAME.get(int(o.side), "BUY"), "price_usdt": o.px_usdt, "remaining_btc": o.remaining_btc}
                for o in self.trader.orders()
            ],
            "counters": {
                k: int(c.get(k, 0)) for k in ("decisions", "fills", "rejects", "reconciles", "heartbeats_missed")
            },
            "shadow": self.shadow.summary() if self.shadow is not None else None,
        }

    def params_summary(self) -> dict[str, Any]:
        """GET /api/params (dashboard params v1): the active file and whether it may trade live."""
        p = self.params
        why = live_refusal(p, self.config)
        out: dict[str, Any] = {
            "v": 1,
            "version": str(p["version"]),
            "symbol": str(p.get("symbol") or self.config["symbol"]),
            "fitted_on": p.get("fitted_on"),
            "validation": p.get("validation"),
            "live_ready": why is None,
        }
        if why is not None:
            out["refusal"] = why
        return out

    def metrics_text(self) -> str:
        st = self.state()
        g = {
            "inventory_btc": st.get("inventory_btc", 0.0),
            "equity_usdt": st.get("pnl", {}).get("equity_usdt", 0.0),
            "health_level": float(E.HEALTH_NAMES.index(st.get("health", "green"))),
            "risk_state": float(E.RISK_STATE_NAMES.index(st.get("risk_state", "ok"))),
            "open_orders": float(len(st.get("orders", []))),
            "regime_entropy": st.get("regime", {}).get("entropy", 0.0),
            "exchange_time_ms": float(st.get("ts_ms", 0)),
        }
        for j, v in enumerate(st.get("regime", {}).get("pi", [])):
            g[f"regime_pi_{j}"] = v
        return self.metrics.prometheus(g)

    # ------------------------------------------------------------ the loop

    def run(self, link: P.LinkClient, stop: threading.Event | None = None) -> None:
        """Serve one gateway connection until it closes or stop is set."""
        stop = stop or threading.Event()
        hb = self.s.heartbeat_s
        next_hb = time.monotonic()
        last_rx = time.monotonic()
        silent = False
        try:
            while not stop.is_set():
                now = time.monotonic()
                if not self.s.sync and now >= next_hb:
                    link.send(P.message("heartbeat", self.clock_ms, wall_ms()))
                    self.metrics.inc("sent_heartbeat")
                    next_hb = now + hb
                for m in self.run_commands() if not self.commands.empty() else []:
                    link.send(m)
                msg = link.poll(max(1e-3, min(0.05, next_hb - now)) if not self.s.sync else 0.05)
                if msg is None:
                    if not self.s.sync and not silent and time.monotonic() - last_rx > self.s.missed_heartbeats * hb:
                        silent = True
                        self.metrics.inc("heartbeats_missed")
                        self.stream.on_disconnect()
                        self.log.write(self.clock_ms or wall_ms(), {"kind": "gateway_silent", "ts_ms": self.clock_ms})
                    self._publish()
                    continue
                last_rx = time.monotonic()
                silent = False
                for m in self.handle(msg):
                    link.send(m)
                self._publish()
        finally:
            self.stream.on_disconnect()
            self.log.flush()
            if self.shadow is not None:
                self.shadow.log.flush()
            self._publish(force=True)

    def close(self) -> None:
        self.log.close()
        if self.shadow is not None:
            self.shadow.log.close()
            self.shadow.close()
        self.trader.close()


def _assets(config: dict[str, Any]) -> tuple[str, str]:
    sym = str(config["symbol"])
    for q in ("USDT", "USDC", "FDUSD", "BUSD", "BTC", "ETH"):
        if sym.endswith(q) and len(sym) > len(q):
            return q, sym[: -len(q)]
    return "USDT", sym


def serve_forever(
    runner: LiveRunner,
    host: str,
    port: int,
    stop: threading.Event,
    backoff: tuple[float, float] = (1.0, 30.0),
    on_connect: Callable[[], None] | None = None,
) -> None:
    """Connect to the gateway and run; reconnect with exponential backoff until stop is set."""
    delay = backoff[0]
    while not stop.is_set():
        try:
            with P.LinkClient(host, port) as link:
                delay = backoff[0]
                runner.metrics.inc("connects")
                if on_connect:
                    on_connect()
                runner.run(link, stop)
        except (OSError, ConnectionError, P.ProtocolError) as exc:
            runner.metrics.inc("disconnects")
            runner.log.write(
                runner.clock_ms or wall_ms(), {"kind": "link", "ts_ms": runner.clock_ms, "error": str(exc)[:200]}
            )
        if stop.wait(delay):
            break
        delay = min(backoff[1], delay * 2)


def main(argv: list[str] | None = None) -> int:
    from ares.api.server import DashboardServer
    from ares.backtest.mm_backtest import load_sim_config
    from ares.core.config import load_config
    from ares.core.params import load_params

    ap = argparse.ArgumentParser(prog="python -m ares.live.runner", description="the live loop (M7)")
    ap.add_argument("--params", required=True, help="parameter file (live_refusal applies)")
    ap.add_argument("--shadow", default=None, help="candidate parameter file to run on paper alongside")
    ap.add_argument("--config", default=None)
    ap.add_argument(
        "--sim", default=None, help="decision interval and flatten-on-kill come from here (as in backtests)"
    )
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--dashboard-port", type=int, default=None)
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    ap.add_argument("--proposals", action="store_true", help="write re-fit proposals to config/params/proposals/")
    ap.add_argument("--sync", action="store_true", help="lockstep with a replay gateway (tests)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config) if args.config else load_config()
    sim = load_sim_config(args.sim) if args.sim else load_sim_config()
    params = load_params(args.params)
    shadow = load_params(args.shadow) if args.shadow else None
    from ares.adaptive.online_calibration import PROPOSALS_DIR

    settings = RunnerSettings(
        sync=args.sync,
        heartbeat_s=float(cfg["wire"]["heartbeat_s"]),
        missed_heartbeats=int(cfg["wire"]["missed_heartbeats"]),
        log_dir=Path(args.log_dir),
        proposals_dir=PROPOSALS_DIR if args.proposals else None,
    )
    try:
        runner = LiveRunner(E.Library(), cfg, params, sim, settings, shadow)
    except LiveRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 3
    stop = threading.Event()
    token = os.environ.get("ARES_DASHBOARD_TOKEN", "")
    dash = None
    if len(token) >= 16:
        dash = DashboardServer(
            runner.state,
            runner.params_summary,
            runner.kill,
            runner.resume,
            token,
            cfg["dashboard"]["host"],
            args.dashboard_port if args.dashboard_port is not None else int(cfg["dashboard"]["port"]),
            float(cfg["dashboard"]["stream_hz"]),
            metrics=runner.metrics_text,
            static_dir=DASHBOARD_DIST if (DASHBOARD_DIST / "index.html").is_file() else None,
        ).start()
        print(f"dashboard on {dash.url}", file=sys.stderr)
    else:
        print("ARES_DASHBOARD_TOKEN not set (16+ characters): dashboard disabled", file=sys.stderr)
    try:
        serve_forever(runner, args.host or cfg["wire"]["host"], args.port or int(cfg["wire"]["port"]), stop)
    except KeyboardInterrupt:
        stop.set()
    finally:
        if dash:
            dash.stop()
        runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
