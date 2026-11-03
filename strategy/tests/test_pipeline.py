"""Phase 1 data pipeline: reader, independent sync replay, time accounting, columnar files, quality gate."""

import gzip
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ares.data import quality as Q
from ares.data.ndjson import ReadStats, events_to_records, iter_records, load_events, normalize_record
from ares.data.replay import replay_records
from ares.data.store import convert_day, load

T0 = Q.day_start_ms("2026-11-02")
SNAP = {"bids": [["100.00", "1.0"], ["99.00", "2.0"]], "asks": [["101.00", "1.5"], ["102.00", "3.0"]]}


def depth(t, U, u, b=(), a=()):
    return {"k": "depth", "t": t, "E": t - 5, "U": U, "u": u, "b": [list(x) for x in b], "a": [list(x) for x in a]}


def snapshot(t, last_id, source="rest"):
    return {"k": "snapshot", "t": t, "source": source, "lastUpdateId": last_id, **SNAP}


def status(t, event):
    return {"k": "status", "t": t, "event": event}


def session_records():
    """A day fragment with one of every event the replay must account for (times in ms from T0)."""
    return [
        {"k": "meta", "t": T0, "symbol": "BTCUSDT", "venue": "mock", "version": 1},
        status(T0, "start"),
        status(T0 + 10, "connect"),
        depth(T0 + 100, 95, 99),
        depth(T0 + 200, 100, 104, b=[("100.00", "5.0")]),
        snapshot(T0 + 300, 102),  # synced at +300
        depth(T0 + 400, 105, 106, a=[("101.00", "0")]),
        {
            "k": "trade",
            "t": T0 + 450,
            "E": T0 + 445,
            "T": T0 + 445,
            "a": 10,
            "f": 1,
            "l": 1,
            "p": "101.5",
            "q": "0.1",
            "m": False,
        },
        {
            "k": "trade",
            "t": T0 + 460,
            "E": T0 + 455,
            "T": T0 + 455,
            "a": 13,
            "f": 2,
            "l": 2,
            "p": "100.5",
            "q": "0.2",
            "m": True,
        },
        depth(T0 + 1_000, 110, 112),  # gap at +1000 (expected 107)
        {"k": "gap", "t": T0 + 1_000, "reason": "update id gap", "expected": 107, "got": 110},
        snapshot(T0 + 1_500, 111),  # resynced at +1500
        depth(T0 + 2_000, 113, 113, b=[("99.50", "1.0")]),
        depth(T0 + 9_000, 114, 114),  # 7 s silence while synced: stale
        status(T0 + 10_000, "disconnect"),  # lost from +10000
        status(T0 + 12_000, "connect"),
        depth(T0 + 12_100, 200, 201),
        snapshot(T0 + 12_400, 200),  # synced at +12400
        depth(T0 + 13_000, 202, 203),
        status(T0 + 14_000, "stop"),
    ]


def write_gz(path: Path, records, members=1, truncate_bytes=0):
    lines = [(json.dumps(r) + "\n").encode() for r in records]
    chunks = np.array_split(np.arange(len(lines)), members)
    blob = b"".join(gzip.compress(b"".join(lines[i] for i in idx)) for idx in chunks)
    if truncate_bytes:
        blob = blob[:-truncate_bytes]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def test_reader_handles_multiple_members_and_truncation(tmp_path):
    recs = session_records()
    p = write_gz(tmp_path / "a.ndjson.gz", recs, members=3)
    stats = ReadStats()
    assert list(iter_records(p, stats)) == recs
    assert stats.members == 3 and not stats.truncated and stats.bad_lines == 0

    p2 = write_gz(tmp_path / "b.ndjson.gz", recs, members=2, truncate_bytes=15)
    stats2 = ReadStats()
    got = list(iter_records(p2, stats2))
    assert stats2.truncated
    assert 0 < len(got) < len(recs)
    assert got == recs[: len(got)]  # everything before the cut is intact


def test_replay_sync_rules_and_book():
    day = replay_records(session_records(), levels=3)
    assert day.symbol == "BTCUSDT"
    assert day.n_syncs == 3
    assert day.n_snapshots == 3
    assert [g["expected"] for g in day.replay_gaps] == [107]
    assert len(day.recorder_gaps) == 1
    # First synced row: snapshot + event 100..104 applied (95..99 dropped).
    first = np.flatnonzero(day.book_t == T0 + 300)[0]
    np.testing.assert_allclose(day.bid_px[first], [100.0, 99.0, np.nan])
    np.testing.assert_allclose(day.bid_qty[first], [5.0, 2.0, 0.0])
    # Next event removes the 101 ask level.
    nxt = np.flatnonzero(day.book_t == T0 + 400)[0]
    np.testing.assert_allclose(day.ask_px[nxt, :2], [102.0, np.nan])
    assert not day.crossed.any()
    assert day.book_uid[-1] == 203


def test_time_accounting_is_exact():
    day = replay_records(session_records())
    assert day.first_t == T0 and day.last_t == T0 + 14_000
    lost = {}
    for a, b, cause in day.lost_intervals:
        lost[cause] = lost.get(cause, 0) + (b - a)
    # startup 0..300, gap 1000..1500, stale 2000..9000, disconnect 10000..12400, stopped none (stop is the last record).
    assert lost == {"startup": 300, "gap": 500, "stale": 7_000, "disconnect": 2_400}
    assert day.synced_ms == 14_000 - sum(lost.values())
    assert day.synced_ms + sum(lost.values()) == day.last_t - day.first_t


def test_clean_stop_ends_the_recording_but_a_restart_is_downtime():
    late = {
        "k": "trade",
        "t": T0 + 14_020,
        "E": T0 + 14_015,
        "T": T0 + 14_015,
        "a": 14,
        "f": 3,
        "l": 3,
        "p": "100.5",
        "q": "0.1",
        "m": True,
    }
    day = replay_records(session_records() + [late])  # a record stamped just after the stop
    assert day.last_t == T0 + 14_000
    assert "stopped" not in {c for _, _, c in day.lost_intervals}
    restart = [
        status(T0 + 20_000, "start"),
        status(T0 + 20_010, "connect"),
        depth(T0 + 20_100, 300, 300),
        snapshot(T0 + 20_200, 300),
    ]
    day = replay_records(session_records() + restart)
    lost = {c: b - a for a, b, c in day.lost_intervals if c == "stopped"}
    assert lost == {"stopped": 6_200}  # stop at +14000 until the new session synced at +20200


def test_out_of_order_times_never_give_negative_intervals():
    # The tail of a day after rotation: records stamped with receive latency, then a stop
    # stamped earlier than all of them (a clock behind the receive times).
    t1 = T0 + 18
    recs = [
        {"k": "meta", "t": t1, "symbol": "BTCUSDT", "venue": "mock", "version": 1},
        snapshot(t1, 102, source="local"),
        depth(t1, 103, 104),
        status(T0, "stop"),
    ]
    day = replay_records(recs)
    assert all(b >= a for a, b in day.synced_intervals)
    assert all(b >= a for a, b, _ in day.lost_intervals)
    assert day.last_t >= day.first_t
    r = Q.day_report(day, "2026-11-02")
    assert r["synced_hours"] >= 0
    assert 0.0 <= r["lost_fraction_of_day"] <= 1.0


def test_crossed_book_is_flagged():
    recs = [
        status(T0, "start"),
        depth(T0 + 1, 10, 10),
        snapshot(T0 + 2, 10),
        depth(T0 + 3, 11, 11, b=[("101.50", "1.0")]),
        depth(T0 + 4, 12, 12, b=[("101.50", "0")]),
    ]
    day = replay_records(recs)
    assert day.crossed.tolist() == [False, True, False]


def test_report_counts_missing_trades_and_clock(tmp_path):
    day = replay_records(session_records())
    rep = Q.day_report(day, "2026-11-02")
    assert rep["missing_trade_ids"] == 2  # ids 10 and 13
    assert rep["clock_offset"]["median_ms"] == pytest.approx(5.0)
    assert rep["replay_gaps"] == 1
    assert not rep["complete_day"]
    assert rep["lost_seconds_by_cause"]["stale"] == pytest.approx(7.0)


def test_record_load_round_trip_gives_identical_events(tmp_path):
    recs = session_records() + [checkpoint(T0 + 13_500, 203, bids=[("100.00", "5.0")], asks=[("102.00", "3.0")])]
    p = write_gz(tmp_path / "rt.ndjson.gz", recs, members=2)
    ev = load_events(p)
    assert ev.n_depth == sum(r["k"] == "depth" for r in recs)
    assert ev.depth_offsets[-1] == len(ev.lvl_px)
    assert ev.trade_a.tolist() == [10, 13]
    assert events_to_records(ev) == [normalize_record(r) for r in recs]


def test_convert_day_writes_one_columnar_file(tmp_path):
    raw = write_gz(tmp_path / "raw" / "BTCUSDT" / "2026-11-02.ndjson.gz", session_records())
    rep = convert_day(raw, tmp_path / "clean", tmp_path / "reports", levels=4)
    files = sorted(p.name for p in (tmp_path / "clean" / "BTCUSDT").iterdir())
    assert files == ["2026-11-02.npz"]
    day = load(tmp_path / "clean" / "BTCUSDT" / "2026-11-02.npz")
    assert day["book_bid_px"].shape == (rep["book_rows"], 4)
    assert day["book_t_ms"].dtype == np.int64 and np.all(np.diff(day["book_t_ms"]) >= 0)
    assert day["trade_agg_id"].tolist() == [10, 13]
    assert day["trade_buyer_maker"].tolist() == [False, True]
    saved = json.loads((tmp_path / "reports" / "BTCUSDT" / "2026-11-02.quality.json").read_text())
    assert saved["date"] == "2026-11-02" and saved["gzip_members"] == 1


# ---------------------------------------------------------------- checkpoints


def checkpoint(t, last_id, bids, asks):
    return {
        "k": "checkpoint",
        "t": t,
        "lastUpdateId": last_id,
        "bids": [list(x) for x in bids],
        "asks": [list(x) for x in asks],
    }


def checkpoint_session(extra):
    """Snapshot at 100, then e1 = 101, e2 = 102..104, e3 = 105, e4 = 106; `extra` records are
    inserted at fixed positions: 'late' after e3, 'early' before e4."""
    base = [
        status(T0, "start"),
        depth(T0 + 10, 100, 100),
        snapshot(T0 + 20, 100),
        depth(T0 + 100, 101, 101, b=[("100.00", "5.0")]),
        depth(T0 + 200, 102, 104, b=[("98.00", "1.0")], a=[("101.00", "0")]),
        depth(T0 + 300, 105, 105, b=[("99.00", "0")]),
    ]
    tail = [depth(T0 + 500, 106, 106, a=[("103.00", "2.0")])]
    return base + extra + tail


def by_id(day):
    return {c["lastUpdateId"]: c for c in day.checkpoints}


def test_checkpoint_arriving_late_is_rebuilt_from_the_undo_log():
    cp = checkpoint(
        T0 + 350, 101, bids=[("100.00", "5.0"), ("99.00", "2.0")], asks=[("101.00", "1.5"), ("102.00", "3.0")]
    )
    c = by_id(replay_records(checkpoint_session([cp])))[101]
    assert c["status"] == "match" and c["compared_levels"] == 4 and c["excluded_levels"] == 0


def test_checkpoint_inside_an_event_range_excludes_that_events_levels():
    # X = 103 sits inside e2 (102..104): compare the state before e2, without bid 98 and ask 101.
    cp = checkpoint(
        T0 + 350, 103, bids=[("100.00", "5.0"), ("99.00", "2.0"), ("98.00", "0.7")], asks=[("102.00", "3.0")]
    )
    c = by_id(replay_records(checkpoint_session([cp])))[103]
    assert c["status"] == "match" and c["excluded_levels"] == 2


def test_checkpoint_arriving_early_waits_for_its_update_id():
    cp = checkpoint(
        T0 + 350, 106, bids=[("100.00", "5.0"), ("98.00", "1.0")], asks=[("102.00", "3.0"), ("103.00", "2.0")]
    )
    c = by_id(replay_records(checkpoint_session([cp])))[106]
    assert c["status"] == "match"


def test_wrong_checkpoint_is_a_mismatch_and_pre_sync_is_unverifiable():
    bad = checkpoint(T0 + 350, 105, bids=[("100.00", "5.0"), ("98.00", "1.5")], asks=[("102.00", "3.0")])
    old = checkpoint(T0 + 360, 50, bids=[], asks=[])
    cps = by_id(replay_records(checkpoint_session([bad, old])))
    assert cps[105]["status"] == "mismatch"
    assert cps[105]["mismatches"] == [{"side": "bid", "price": 98.0, "replay": 1.0, "checkpoint": 1.5}]
    assert cps[50]["status"] == "unverifiable"


def test_checkpoint_pending_across_a_gap_is_unverifiable_and_fails_the_day():
    cp = checkpoint(T0 + 350, 300, bids=[], asks=[])
    recs = checkpoint_session([cp]) + [depth(T0 + 600, 400, 401)]  # gap before 300 is reached
    day = replay_records(recs)
    assert by_id(day)[300]["status"] == "unverifiable"
    rep = Q.day_report(day, "2026-11-02")
    assert rep["checkpoints"]["unverifiable"] == 1 and not Q.checkpoints_ok(rep)


def test_high_volatility_windows():
    rng = np.random.default_rng(0)
    t = np.arange(0, 3 * 3600 * 1000, 500, dtype=np.int64)  # 3 h at 2 Hz
    r = rng.normal(0, 0.2e-4, len(t))
    burst = (t >= 3600_000) & (t < 3600_000 + 5 * 60_000)  # 5 minutes at 10x volatility
    r[burst] *= 10
    mid = 67_000 * np.exp(np.cumsum(r))
    out = Q.high_vol_windows(t, mid)
    assert len(out["windows"]) == 1
    w = out["windows"][0]
    assert w["start_ms"] == 3600_000 and w["end_ms"] == 3600_000 + 5 * 60_000
    assert w["peak_ratio"] > 4


def test_m1_gate_needs_seven_consecutive_good_days():
    def rep(date, complete=True, lost=0.0, matched=144, total=144):
        return {
            "date": date,
            "complete_day": complete,
            "lost_fraction_of_day": lost,
            "volatility": {"windows": []},
            "checkpoints": {"matched": matched, "total": total},
        }

    days = [rep(f"2026-11-{d:02d}") for d in range(1, 8)]
    g = Q.dataset_gate(days)
    assert g["passed"] and len(g["longest_consecutive_run"]) == 7
    days[3] = rep("2026-11-04", lost=0.002)  # breaks the run: 3 + 3
    assert not Q.dataset_gate(days)["passed"]
    days[3] = rep("2026-11-04", matched=143)  # one unmatched checkpoint also breaks it
    assert not Q.dataset_gate(days)["passed"]
    days[3] = rep("2026-11-04", matched=0, total=0)  # checkpoints switched off: not verifiable
    assert not Q.dataset_gate(days)["passed"]
    days = [rep(f"2026-11-{d:02d}") for d in (1, 2, 3, 5, 6, 7, 8)]  # a missing day breaks the run
    assert len(Q.dataset_gate(days)["longest_consecutive_run"]) == 4
    md = Q.render_markdown(
        [
            {
                **rep("2026-11-04"),
                "recorded_hours": 24,
                "replay_gaps": 0,
                "status_counts": {},
                "crossed_rows": 0,
                "missing_trade_ids": 0,
                "clock_offset": {},
                "lost_seconds_by_cause": {},
                "truncated_file": False,
            }
        ],
        g,
    )
    assert "| 2026-11-04 | yes |" in md and "144/144" in md


GATEWAY = Path(__file__).resolve().parents[2] / "gateway"
TSX = GATEWAY / "node_modules" / "tsx" / "dist" / "cli.mjs"


needs_gateway = pytest.mark.skipif(
    shutil.which("node") is None or not TSX.exists(), reason="node or gateway dependencies missing"
)


def record_mock(out: Path, *args: str) -> list[Path]:
    subprocess.run(
        ["node", str(TSX), "src/index.ts", "record", "--venue", "mock", "--fast", "--out", str(out), *args],
        cwd=GATEWAY,
        check=True,
        capture_output=True,
        timeout=300,
    )
    return sorted(out.rglob("*.ndjson.gz"))


@needs_gateway
def test_gateway_recording_round_trip_and_checkpoints(tmp_path):
    """TypeScript writes, Python loads: identical events, and every checkpoint reproduced."""
    (f,) = record_mock(tmp_path / "raw", "--duration-s", "400", "--seed", "4", "--checkpoint-s", "30")
    assert events_to_records(load_events(f)) == [normalize_record(r) for r in iter_records(f)]
    rep = convert_day(f, tmp_path / "clean", tmp_path / "reports")
    assert rep["replay_gaps"] == 0 and rep["crossed_rows"] == 0 and rep["missing_trade_ids"] == 0
    assert set(rep["lost_seconds_by_cause"]) <= {"startup"} and rep["lost_seconds_by_cause"].get("startup", 0) < 1.0
    cp = rep["checkpoints"]
    assert cp["total"] >= 12 and cp["matched"] == cp["total"], cp["failures"]


@needs_gateway
def test_injected_gap_is_flagged_by_the_quality_report(tmp_path):
    (f,) = record_mock(tmp_path / "raw", "--duration-s", "200", "--seed", "6", "--drop-steps", "900")
    rep = convert_day(f, tmp_path / "clean", tmp_path / "reports")
    assert rep["replay_gaps"] == 1
    assert rep["recorder_gap_records"] == 1
    assert rep["lost_seconds_by_cause"]["gap"] > 0


@needs_gateway
def test_midnight_rotation_new_day_needs_no_rest_resync(tmp_path):
    start = Q.day_start_ms("2026-11-03") - 60_000  # one simulated minute before midnight
    files = record_mock(
        tmp_path / "raw", "--duration-s", "180", "--seed", "8", "--checkpoint-s", "20", "--start-ms", str(start)
    )
    assert [f.name for f in files] == ["2026-11-02.ndjson.gz", "2026-11-03.ndjson.gz"]
    rep = convert_day(files[1], tmp_path / "clean", tmp_path / "reports")
    assert rep["lost_seconds_by_cause"] == {}  # synced from the first record via the local snapshot
    assert rep["snapshots"] == 1 and rep["replay_gaps"] == 0
    assert rep["checkpoints"]["total"] >= 4 and rep["checkpoints"]["matched"] == rep["checkpoints"]["total"]
