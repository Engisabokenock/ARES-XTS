"""Market-making backtest of one recorded day: one call into the C++ simulator.

    events  the day's book rows become depth messages (each row diffed against the
            previous one; a row that starts a continuous stretch is a snapshot),
            trades keep their exchange time and aggressor, and the regime vector
            every 100 ms and the model-health level come from the causal regime
            stream (live/regime_stream.py), the very code the live runner steps,
            so the backtest's engine sees what the live engine would. Within one
            millisecond the order is trade, depth, regime, health (a depth event
            reflects the trades before it).
    run     ares_sim_run: the engine quotes through the quote manager into the
            simulated exchange (engine/include/ares/simulator.hpp) under
            config/base.json, the parameter file and config/sim.json.
    report  the PnL split (backtest/pnl_split.py), markouts per horizon and regime
            (execution/markout.py), and the usual summary numbers.

The parameter file's validation block is not required offline: the backtest is
what produces it.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator

from ares.backtest.pnl_split import pnl_split
from ares.core import engine as E
from ares.core.config import load_config
from ares.core.params import load_params, n_states
from ares.core.paths import CONFIG_DIR, DATA_DIR, PARAMS_DIR
from ares.data.observations import Segment, row_segments
from ares.data.store import load
from ares.execution.markout import markout_table
from ares.live import regime_stream as S
from ares.models import regime as R

MS = 1_000_000  # ns per ms
BOOK_CHUNK = 65_536  # book rows diffed at a time
PRIORITY = {E.EV_TRADE: 0, E.EV_BOOK_CLEAR: 1, E.EV_BOOK_LEVEL: 2, E.EV_REGIME: 3, E.EV_HEALTH: 4}


def load_sim_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else CONFIG_DIR / "sim.json"
    doc: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    schema = json.loads((CONFIG_DIR / "sim.schema.json").read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        raise ValueError(f"{p}: {'.'.join(map(str, errors[0].path)) or '(root)'}: {errors[0].message}")
    return doc


def offline_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = json.loads(json.dumps(config if config is not None else load_config()))
    cfg["live"]["require_validation"] = False
    return cfg


# ---------------------------------------------------------------- events


def book_events(day: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    """Depth messages from top-K snapshot rows: (ts_ns, kind, side, px, qty) columns.

    Row r of a stretch is compared with row r-1: a level whose price is new or
    whose quantity changed is sent, a price that left the view is removed. The
    first row of each continuous stretch is a snapshot (a clear, then its levels).
    """
    E_ms = day["book_E_ms"].astype(np.int64)
    n = len(E_ms)
    starts = np.zeros(n, bool)
    for a, _ in row_segments(day):
        starts[a] = True
    cols: list[list[np.ndarray]] = [[], [], [], [], []]

    def emit(rows: np.ndarray, kind: int, side: int, px: np.ndarray, qty: np.ndarray) -> None:
        cols[0].append(E_ms[rows] * MS)
        cols[1].append(np.full(len(rows), kind, np.int32))
        cols[2].append(np.full(len(rows), side, np.int32))
        cols[3].append(px.astype(float))
        cols[4].append(qty.astype(float))

    snap = np.flatnonzero(starts)
    emit(snap, E.EV_BOOK_CLEAR, 0, np.zeros(len(snap)), np.zeros(len(snap)))
    for side, (pk, qk) in enumerate((("book_bid_px", "book_bid_qty"), ("book_ask_px", "book_ask_qty"))):
        P, Q = day[pk].astype(float), day[qk].astype(float)
        valid = np.isfinite(P) & (Q > 0)
        # Snapshot rows: every visible level.
        r, j = np.nonzero(valid & starts[:, None])
        emit(r, E.EV_BOOK_LEVEL, side, P[r, j], Q[r, j])
        # Row r against row r - 1, in chunks so the (rows, K, K) comparison stays small.
        for c0 in range(1, n, BOOK_CHUNK):
            c1 = min(n, c0 + BOOK_CHUNK)
            cur, prev = P[c0:c1], P[c0 - 1 : c1 - 1]
            cq, pq = Q[c0:c1], Q[c0 - 1 : c1 - 1]
            cv, pv = valid[c0:c1], valid[c0 - 1 : c1 - 1]
            eq = (cur[:, :, None] == prev[:, None, :]) & cv[:, :, None] & pv[:, None, :]
            matched = eq.any(axis=2)
            qprev = np.where(eq, pq[:, None, :], 0.0).sum(axis=2)
            diff_rows = ~starts[c0:c1, None]
            r, j = np.nonzero(cv & (~matched | (qprev != cq)) & diff_rows)
            emit(r + c0, E.EV_BOOK_LEVEL, side, cur[r, j], cq[r, j])
            r, k = np.nonzero(pv & ~eq.any(axis=1) & diff_rows)
            emit(r + c0, E.EV_BOOK_LEVEL, side, prev[r, k], np.zeros(len(r)))
    return tuple(np.concatenate(c) if c else np.zeros(0) for c in cols)


def trade_events(day: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    T = day["trade_T_ms"].astype(np.int64) * MS
    side = np.where(day["trade_buyer_maker"].astype(bool), -1, 1).astype(np.int32)
    return (
        T,
        np.full(len(T), E.EV_TRADE, np.int32),
        side,
        day["trade_price"].astype(float),
        day["trade_qty"].astype(float),
    )


def regime_series(segments: list[Segment], p: R.JumpHMMParams) -> tuple[np.ndarray, np.ndarray]:
    """Causal regime probabilities at every grid time of every stretch (each filtered from the stationary law)."""
    ts, pis = [], []
    stat = p.stationary()
    for s in segments:
        alpha = R.forward_filter(s.x_bps, p.copy(pi0=stat))[0] if len(s.x_bps) else np.zeros((0, p.n_states))
        ts.append(s.t_ms)
        pis.append(np.vstack([stat[None, :], alpha]))
    if not ts:
        return np.zeros(0, np.int64), np.zeros((0, p.n_states))
    pi = np.concatenate(pis)
    return np.concatenate(ts), pi / pi.sum(axis=1, keepdims=True)


def regime_events(t_ms: np.ndarray, pi: np.ndarray) -> tuple[np.ndarray, ...]:
    n, k = pi.shape
    ts = np.repeat(t_ms.astype(np.int64) * MS, k)
    return (
        ts,
        np.full(n * k, E.EV_REGIME, np.int32),
        np.tile(np.arange(k, dtype=np.int32), n),
        pi.reshape(-1).astype(float),
        np.zeros(n * k),
    )


def merge_events(*groups: tuple[np.ndarray, ...]) -> E.EventArrays:
    """One time-ordered stream: by time, then trade < depth < regime, then original order."""
    ts = np.concatenate([g[0] for g in groups]).astype(np.int64)
    kind = np.concatenate([g[1] for g in groups]).astype(np.int32)
    side = np.concatenate([g[2] for g in groups]).astype(np.int32)
    px = np.concatenate([g[3] for g in groups]).astype(float)
    qty = np.concatenate([g[4] for g in groups]).astype(float)
    prio = np.zeros(len(kind), np.int8)
    for k, v in PRIORITY.items():
        prio[kind == k] = v
    order = np.lexsort((np.arange(len(ts)), prio, ts))
    # A depth message must stay together: within one (ts, depth) group the clear comes first
    # and the levels follow in their original order, which the lexsort keeps.
    return E.EventArrays(ts[order], kind[order], side[order], px[order], qty[order])


def hmm_from_params(doc: dict[str, Any]) -> R.JumpHMMParams:
    assert n_states(doc) == len(doc["hmm"]["sigma"])
    return S.hmm_from_params(doc)


def health_events(t_ms: np.ndarray, level: np.ndarray) -> tuple[np.ndarray, ...]:
    n = len(t_ms)
    return (
        t_ms.astype(np.int64) * MS,
        np.full(n, E.EV_HEALTH, np.int32),
        level.astype(np.int32),
        np.zeros(n),
        np.zeros(n),
    )


def stream_for(
    market: E.EventArrays, params: dict[str, Any], library: E.Library, config: dict[str, Any] | None = None
) -> S.StreamRows:
    """The regime stream's rows over a replayable market stream (book and trades, merged)."""
    ts, rep, top = library.book_tops(market)
    last_ms = int(market.ts_ns[-1] // MS) if len(market) else 0
    dt_ms = int(round(float(params["hmm"]["dt_s"]) * 1000))
    return S.stream_rows(ts // MS, rep, top, last_ms, params, library, config, dt_ms=dt_ms)


def day_events(
    day: dict[str, np.ndarray],
    params: dict[str, Any],
    library: E.Library | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[E.EventArrays, np.ndarray, np.ndarray]:
    """The simulator's input for one day, plus the regime series (grid times, probabilities)."""
    lib = library if library is not None else E.Library()
    market = merge_events(book_events(day), trade_events(day))
    rows = stream_for(market, params, lib, config)
    ev = merge_events(
        _cols(market), regime_events(rows.t_ms, rows.pi), health_events(rows.health_t_ms, rows.health_level)
    )
    return ev, rows.t_ms, rows.pi


def _cols(ev: E.EventArrays) -> tuple[np.ndarray, ...]:
    return (ev.ts_ns, ev.kind, ev.side, ev.px, ev.qty)


# ---------------------------------------------------------------- run and report


@dataclass
class BacktestResult:
    run: E.SimRun
    split: dict[str, Any]
    markouts: dict[str, Any]
    summary: dict[str, Any]
    timings: dict[str, float] = field(default_factory=dict)


def _mid_series(day: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    bid, ask = day["book_bid_px"][:, 0], day["book_ask_px"][:, 0]
    mid = 0.5 * (bid + ask)
    ok = np.isfinite(mid) & (bid < ask)
    return day["book_E_ms"][ok].astype(np.int64) * MS, mid[ok]


def sharpe_1min(equity: np.ndarray) -> float | None:
    """Sharpe ratio of 1-minute equity changes, annualised (525 600 minutes a year); None if undefined."""
    if len(equity) < 3:
        return None
    t = equity["ts_ns"]
    eq = equity["equity_usdt"]
    minute = (t - t[0]) // (60 * 1_000_000_000)
    last = np.flatnonzero(np.diff(minute, append=minute[-1] + 1))
    r = np.diff(eq[last])
    if len(r) < 2 or not np.std(r) > 0:
        return None
    return float(np.mean(r) / np.std(r, ddof=1) * math.sqrt(525_600))


def backtest_arrays(
    day: dict[str, np.ndarray],
    params: dict[str, Any],
    config: dict[str, Any] | None = None,
    sim: dict[str, Any] | None = None,
    library: E.Library | None = None,
    markout_s: float = 5.0,
    horizons_s: tuple[float, ...] = (1.0, 5.0, 30.0),
) -> BacktestResult:
    """Backtest one day given its columnar arrays (store.load layout)."""
    lib = library if library is not None else E.Library()
    cfg = offline_config(config)
    sc = sim if sim is not None else load_sim_config()
    t0 = time.perf_counter()
    ev, _, _ = day_events(day, params, lib, cfg)
    t1 = time.perf_counter()
    run = E.sim_run(lib, ev, cfg, params, sc)
    t2 = time.perf_counter()
    mid_t, mid_px = _mid_series(day)
    start_cash = float(cfg["account"]["start_cash_usdt"])
    split = pnl_split(run.fills, mid_t, mid_px, run.result, start_cash, markout_s)
    marks = markout_table(run.fills, mid_t, mid_px, horizons_s, float(cfg["exchange"]["maker_fee_rate"]))
    t3 = time.perf_counter()
    r = run.result
    hours = float(ev.ts_ns[-1] - ev.ts_ns[0]) / 3.6e12 if len(ev) else 0.0
    summary = {
        "pnl_usdt": r["pnl_usdt"],
        "fees_usdt": r["fees_usdt"],
        "max_drawdown": r["max_drawdown"],
        "sharpe_1min_annualised": sharpe_1min(run.equity),
        "fills": r["n_fills"],
        "maker_fills": r["n_maker_fills"],
        "taker_fills": r["n_taker_fills"],
        "fills_per_hour": r["n_fills"] / hours if hours > 0 else None,
        "volume_btc": r["volume_btc"],
        "orders": r["n_orders"],
        "cancels": r["n_cancels"],
        "post_only_rejects": r["n_post_only_rejects"],
        "rate_limited": r["n_rate_limited"],
        "final_inventory_btc": r["final_inventory_btc"],
        "max_abs_inventory_btc": r["max_abs_inventory_btc"],
        "killed": bool(r["killed"]),
        "events": len(ev),
        "hours": hours,
    }
    return BacktestResult(
        run, split, marks, summary, {"events_s": t1 - t0, "sim_s": t2 - t1, "report_s": t3 - t2, "total_s": t3 - t0}
    )


def backtest_day(
    path: str | Path,
    params: dict[str, Any] | str | Path,
    config: dict[str, Any] | None = None,
    sim: dict[str, Any] | None = None,
    library: E.Library | None = None,
    markout_s: float = 5.0,
) -> BacktestResult:
    doc = params if isinstance(params, dict) else load_params(params)
    return backtest_arrays(load(path), doc, config, sim, library, markout_s)


def render_markdown(day: str, version: str, res: BacktestResult) -> str:
    s, sp = res.summary, res.split
    lines = [
        f"# Backtest — {day} with {version}",
        "",
        f"PnL **{s['pnl_usdt']:.4f} USDT** after {s['fees_usdt']:.4f} USDT fees; max drawdown {s['max_drawdown']:.4%}; "
        f"{s['fills']} fills ({s['maker_fills']} maker, {s['taker_fills']} taker), {s['orders']} orders, "
        f"{s['cancels']} cancels, {s['post_only_rejects']} post-only rejects, {s['rate_limited']} rate-limited; "
        f"final inventory {s['final_inventory_btc']:.5f} BTC (max |q| {s['max_abs_inventory_btc']:.5f}); "
        f"killed: {s['killed']}.",
        "",
        "## PnL split",
        "",
        "| Spread captured | Adverse selection | Fees | Inventory | Total | Engine total | Difference |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| {sp['spread_usdt']:.6f} | {sp['adverse_selection_usdt']:.6f} | {sp['fees_usdt']:.6f} | "
        f"{sp['inventory_usdt']:.6f} | {sp['total_usdt']:.6f} | {sp['engine_total_usdt']:.6f} | {sp['residual_usdt']:.2e} |",
        "",
        f"Total = spread − adverse selection − fees + inventory; adverse selection measured over {sp['horizon_s']:g} s.",
        "",
        "## Markouts (bps, positive = in our favour)",
        "",
        "| Horizon s | Fills | Mean vs fill price | Mean mid move | Fill share adverse |",
        "| --- | --- | --- | --- | --- |",
    ]
    for h in res.markouts["horizons"]:
        lines.append(
            f"| {h['horizon_s']:g} | {h['n']} | {_f(h['mean_bps'])} | {_f(h['mean_mid_move_bps'])} | {_f(h['adverse_share'])} |"
        )
    lines += [
        "",
        f"ε (maker fee + expected adverse move at {res.markouts['epsilon_horizon_s']:g} s): "
        f"{_f(res.markouts['epsilon_bps'])} bps.",
        "",
        f"Timings: events {res.timings['events_s']:.1f} s, simulator {res.timings['sim_s']:.1f} s, "
        f"report {res.timings['report_s']:.1f} s.",
        "",
    ]
    return "\n".join(lines)


def _f(v: Any) -> str:
    return "-" if v is None else f"{v:.4g}"


def cli_backtest(args: argparse.Namespace) -> int:
    clean = Path(args.clean_dir) if args.clean_dir else DATA_DIR / "clean" / args.symbol
    path = clean / f"{args.day}.npz"
    if not path.exists():
        print(f"no daily file {path}; run `python -m ares convert` first")
        return 1
    if args.params:
        ppath = Path(args.params)
    else:
        released = sorted(PARAMS_DIR.glob("????-??-??_v*.json"))
        ppath = released[-1] if released else PARAMS_DIR / "example.json"
    params = load_params(ppath)
    sim = load_sim_config(args.sim)
    res = backtest_day(path, params, sim=sim, markout_s=args.markout_s)
    out = Path(args.report_dir) if args.report_dir else DATA_DIR / "reports" / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.day}_{params['version']}"
    md = render_markdown(args.day, params["version"], res)
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    (out / f"{stem}.json").write_text(
        json.dumps(
            {"summary": res.summary, "split": res.split, "markouts": res.markouts, "timings": res.timings},
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    print(md)
    print(f"written to {out / stem}.md")
    return 0
