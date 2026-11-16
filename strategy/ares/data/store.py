"""One compressed columnar file per recorded day.

    data/clean/<SYMBOL>/<DATE>.npz          book_* columns (one row per applied depth
                                            event, top K levels), trade_* columns and the
                                            synced_* intervals (receive time, ms) in which
                                            the book was continuous
    data/reports/<SYMBOL>/<DATE>.quality.json

Compressed numpy archives keep the pipeline dependency-free; every array is a
column. Missing book levels are NaN price and zero quantity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ares.core.paths import DATA_DIR
from ares.data.ndjson import ReadStats, iter_records
from ares.data.quality import day_report
from ares.data.replay import DayData, replay_records


def convert_day(
    raw_path: str | Path, clean_dir: str | Path | None = None, report_dir: str | Path | None = None, levels: int = 10
) -> dict:
    """Replay one raw day, write its columnar file and quality report; return the report."""
    raw_path = Path(raw_path)
    date = raw_path.name.split(".")[0]
    stats = ReadStats()
    day = replay_records(iter_records(raw_path, stats), levels=levels)
    day.truncated = stats.truncated
    symbol = day.symbol or raw_path.parent.name
    clean = Path(clean_dir or DATA_DIR / "clean") / symbol
    reports = Path(report_dir or DATA_DIR / "reports") / symbol
    clean.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    save_day(clean / f"{date}.npz", day)
    report = day_report(day, date, raw_bytes=raw_path.stat().st_size)
    report["bad_lines"] = stats.bad_lines
    report["gzip_members"] = stats.members
    (reports / f"{date}.quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def save_day(path: Path, day: DayData) -> None:
    np.savez_compressed(
        path,
        book_t_ms=day.book_t,
        book_E_ms=day.book_E,
        book_update_id=day.book_uid,
        book_bid_px=day.bid_px,
        book_bid_qty=day.bid_qty,
        book_ask_px=day.ask_px,
        book_ask_qty=day.ask_qty,
        book_crossed=day.crossed,
        trade_t_ms=day.trade_t,
        trade_T_ms=day.trade_T,
        trade_agg_id=day.trade_id,
        trade_price=day.trade_px,
        trade_qty=day.trade_qty,
        trade_buyer_maker=day.trade_buyer_maker,
        synced_start_ms=np.asarray([a for a, _ in day.synced_intervals], dtype=np.int64),
        synced_end_ms=np.asarray([b for _, b in day.synced_intervals], dtype=np.int64),
    )


def load(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_reports(report_dir: str | Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(report_dir).rglob("*.quality.json"))]
