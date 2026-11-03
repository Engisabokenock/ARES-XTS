"""Data-quality report for one recorded day, and the M1 exit gate.

M1 is done when 7 consecutive complete days are recorded with under 0.1% of
time in gaps and the replay matches every 10-minute REST checkpoint.
High-volatility windows are marked for the stress tests (the README's phase-1
gate also asks for one such event in the dataset).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from datetime import date as _date

import numpy as np

from ares.data.replay import DayData

DAY_MS = 86_400_000


def day_start_ms(day: str) -> int:
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() * 1000)


def microprice(bid_px, bid_qty, ask_px, ask_qty) -> np.ndarray:
    d = bid_qty + ask_qty
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, (bid_px * ask_qty + ask_px * bid_qty) / d, 0.5 * (bid_px + ask_px))


def high_vol_windows(t_ms: np.ndarray, mid: np.ndarray, ratio: float = 4.0, min_minutes: int = 30) -> dict:
    """Flag minutes whose realised volatility is `ratio` times the day's median minute.

    Realised volatility per minute = sqrt(sum of squared 1-second log returns),
    in bps. Consecutive flagged minutes merge into one window.
    """
    ok = np.isfinite(mid) & (mid > 0)
    t_ms, mid = t_ms[ok], mid[ok]
    out = {"median_minute_rv_bps": None, "max_minute_rv_bps": None, "max_abs_minute_return_bps": None, "windows": []}
    if len(t_ms) < 2:
        return out
    sec = t_ms // 1000
    # Last mid of each second, forward-filled across the covered range.
    uniq, last_idx = np.unique(sec[::-1], return_index=True)
    last = mid[::-1][last_idx]
    grid = np.arange(uniq[0], uniq[-1] + 1)
    pos = np.searchsorted(uniq, grid, side="right") - 1
    m = last[pos]
    r = np.diff(np.log(m)) * 1e4
    minute = grid[1:] // 60
    mins, inv = np.unique(minute, return_inverse=True)
    rv = np.sqrt(np.bincount(inv, weights=r * r))
    ret = np.bincount(inv, weights=r)
    if len(mins) < min_minutes:
        return out
    med = float(np.median(rv[rv > 0])) if np.any(rv > 0) else 0.0
    out.update(
        median_minute_rv_bps=med, max_minute_rv_bps=float(rv.max()), max_abs_minute_return_bps=float(np.abs(ret).max())
    )
    if med <= 0:
        return out
    flagged = rv > ratio * med
    start = None
    for i, f in enumerate(np.append(flagged, False)):
        if f and start is None:
            start = i
        elif not f and start is not None:
            seg = slice(start, i)
            out["windows"].append(
                {
                    "start_ms": int(mins[start] * 60_000),
                    "end_ms": int((mins[i - 1] + 1) * 60_000),
                    "peak_ratio": float(rv[seg].max() / med),
                    "net_move_bps": float(ret[seg].sum()),
                }
            )
            start = None
    return out


def day_report(day: DayData, date: str, raw_bytes: int | None = None) -> dict:
    d0 = day_start_ms(date)
    recorded_ms = max(day.last_t - day.first_t, 0)
    synced_ms = day.synced_ms
    lost_by_cause: dict[str, float] = {}
    for a, b, cause in day.lost_intervals:
        lost_by_cause[cause] = lost_by_cause.get(cause, 0.0) + (b - a) / 1000
    complete = day.first_t - d0 <= 60_000 and d0 + DAY_MS - day.last_t <= 60_000

    off = day.clock_offset_ms
    clock = {}
    if len(off):
        slope = float(np.polyfit((day.clock_t - day.clock_t[0]) / 3.6e6, off, 1)[0]) if len(off) > 10 else 0.0
        clock = {
            "median_ms": float(np.median(off)),
            "p01_ms": float(np.percentile(off, 1)),
            "p99_ms": float(np.percentile(off, 99)),
            "max_ms": float(off.max()),
            "min_ms": float(off.min()),
            "drift_ms_per_hour": slope,
        }

    ids = day.trade_id
    if len(ids) > 1:
        steps = np.diff(np.sort(ids))
        missing_trades = int(np.sum(np.where(steps > 1, steps - 1, 0)))
        duplicate_trades = int(np.sum(steps == 0))
    else:
        missing_trades = duplicate_trades = 0

    mid = (
        microprice(day.bid_px[:, 0], day.bid_qty[:, 0], day.ask_px[:, 0], day.ask_qty[:, 0])
        if len(day.book_t)
        else np.zeros(0)
    )
    vol = high_vol_windows(day.book_t, mid)
    n_rows = len(day.book_t)
    cps = day.checkpoints
    checkpoints = {
        "total": len(cps),
        "matched": sum(c["status"] == "match" for c in cps),
        "mismatched": sum(c["status"] == "mismatch" for c in cps),
        "unverifiable": sum(c["status"] == "unverifiable" for c in cps),
        "levels_compared": sum(c.get("compared_levels", 0) for c in cps),
        "failures": [c for c in cps if c["status"] != "match"][:20],
    }
    return {
        "date": date,
        "symbol": day.symbol,
        "venue": day.venue,
        "complete_day": bool(complete),
        "recorded_hours": recorded_ms / 3.6e6,
        "synced_hours": synced_ms / 3.6e6,
        "lost_fraction_of_day": 1.0 - synced_ms / DAY_MS,
        "lost_fraction_of_recording": 1.0 - synced_ms / recorded_ms if recorded_ms else 1.0,
        "lost_seconds_by_cause": lost_by_cause,
        "depth_events": day.n_depth,
        "book_rows": n_rows,
        "replay_gaps": len(day.replay_gaps),
        "recorder_gap_records": len(day.recorder_gaps),
        "snapshots": day.n_snapshots,
        "snapshots_too_old": day.n_snapshots_too_old,
        "syncs": day.n_syncs,
        "status_counts": day.status_counts,
        "crossed_rows": int(day.crossed.sum()),
        "crossed_fraction": float(day.crossed.mean()) if n_rows else 0.0,
        "trades": int(len(ids)),
        "missing_trade_ids": missing_trades,
        "duplicate_trade_ids": duplicate_trades,
        "clock_offset": clock,
        "checkpoints": checkpoints,
        "volatility": vol,
        "truncated_file": day.truncated,
        "raw_bytes": raw_bytes,
    }


def checkpoints_ok(r: dict) -> bool:
    c = r.get("checkpoints") or {}
    return c.get("total", 0) > 0 and c.get("matched", 0) == c["total"]


def dataset_gate(reports: list[dict], min_consecutive: int = 7, max_lost: float = 0.001) -> dict:
    """M1 gate: `min_consecutive` consecutive good days. A good day is complete,
    loses under `max_lost` of its 24 hours, and matches every checkpoint."""
    good = sorted(
        r["date"] for r in reports if r["complete_day"] and r["lost_fraction_of_day"] < max_lost and checkpoints_ok(r)
    )
    best: list[str] = []
    run: list[str] = []
    for d in good:
        if run and _date.fromisoformat(d) - _date.fromisoformat(run[-1]) == timedelta(days=1):
            run.append(d)
        else:
            run = [d]
        if len(run) > len(best):
            best = list(run)
    vol_days = [r["date"] for r in reports if r["date"] in good and r["volatility"]["windows"]]
    return {
        "good_days": good,
        "n_good_days": len(good),
        "longest_consecutive_run": best,
        "days_with_high_vol_event": vol_days,
        "passed": len(best) >= min_consecutive,
        "rule": f">= {min_consecutive} consecutive complete days with < {max_lost:.1%} lost and every checkpoint matched",
    }


def render_markdown(reports: list[dict], gate: dict) -> str:
    lines = [
        "# Data quality report",
        "",
        f"M1 gate: **{'PASSED' if gate['passed'] else 'not yet'}** — longest run "
        f"{len(gate['longest_consecutive_run'])} day(s), {gate['n_good_days']} good day(s) in total; rule: {gate['rule']}.",
        "",
        "| Date | Complete | Recorded h | Lost % of day | Gaps | Disconnects | Checkpoints matched | Crossed rows | Missing trades | Clock median / p99 ms | High-vol windows |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in sorted(reports, key=lambda x: x["date"]):
        c = r["clock_offset"]
        clock = f"{c['median_ms']:.0f} / {c['p99_ms']:.0f}" if c else "-"
        cp = r.get("checkpoints") or {"matched": 0, "total": 0}
        lines.append(
            f"| {r['date']} | {'yes' if r['complete_day'] else 'no'} | {r['recorded_hours']:.2f} | "
            f"{100 * r['lost_fraction_of_day']:.3f} | {r['replay_gaps']} | {r['status_counts'].get('disconnect', 0)} | "
            f"{cp['matched']}/{cp['total']} | {r['crossed_rows']} | {r['missing_trade_ids']} | {clock} | "
            f"{len(r['volatility']['windows'])} |"
        )
    lines += ["", "Lost time by cause (seconds):", ""]
    for r in sorted(reports, key=lambda x: x["date"]):
        causes = ", ".join(f"{k} {v:.1f}" for k, v in sorted(r["lost_seconds_by_cause"].items())) or "none"
        lines.append(f"- {r['date']}: {causes}{' — file truncated' if r['truncated_file'] else ''}")
    return "\n".join(lines) + "\n"
