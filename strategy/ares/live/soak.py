"""Soak test (M7 exit gate): the full stack on the mock venue for hours, memory and heartbeats watched.

    python -m ares.live.soak --hours 48                 # the exit gate
    python -m ares.live.soak --minutes 10 --mock-step-ms 10   # a quick stress run

Runs the TypeScript gateway (`execute --venue mock --orders on`, one node process loading tsx,
so its memory is the gateway's own) and the live loop, exactly
as test_live_integration does, and every `--sample-s` records the resident memory of both
processes and the link counters. Drills keep every path busy: a kill and resume every
`--kill-every-min` minutes and a health-red alarm, cleared and resumed, every
`--health-every-min` minutes.

Verdict (exit 0 pass, 3 fail; a JSON report is written either way):

    memory      (resident set; private commit on Windows, whose working sets are trimmed at will)
                after the warm-up (the first `--warmup-frac` of the run, at least two
                minutes or 20 % of a short run), the least-squares slope of each process's
                RSS is below `--max-slope-mb-per-h`, and its rise from the warm-up median is
                below `--max-growth-mb`
    heartbeats  the engine never missed the gateway's heartbeats (heartbeats_missed = 0),
                the gateway never reported the engine lost, and the engine sent at least
                90 % of the heartbeats the run's length calls for
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ares.core.paths import DATA_DIR, REPO_ROOT

GATEWAY = REPO_ROOT / "gateway"
TSX = GATEWAY / "node_modules" / "tsx" / "dist" / "cli.mjs"


def rss_bytes(pid: int) -> int:
    """Memory of a process, without psutil: resident set on Linux and macOS, private commit on Windows."""
    if sys.platform.startswith("linux"):
        with open(f"/proc/{pid}/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        return 0
    if sys.platform == "win32":

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
        psapi = ctypes.WinDLL("psapi", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
        k32.OpenProcess.restype = ctypes.c_void_p
        h = k32.OpenProcess(0x0400 | 0x0010, False, pid)  # QUERY_INFORMATION | VM_READ
        if not h:
            return 0
        try:
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            ok = psapi.GetProcessMemoryInfo(ctypes.c_void_p(h), ctypes.byref(c), c.cb)
            # Private commit, not the working set: Windows trims working sets at will, which
            # would hide a leak (or fake one); committed private memory only grows if we allocate.
            return int(c.PagefileUsage) if ok else 0
        finally:
            k32.CloseHandle(ctypes.c_void_p(h))
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return int(out.stdout.strip() or 0) * 1024


@dataclass
class Sample:
    t_s: float
    engine_rss_mb: float
    gateway_rss_mb: float
    decisions: int
    fills: int
    heartbeats_sent: int
    heartbeats_missed: int
    gateway_engine_lost: int
    open_orders: int
    health: str
    risk_state: str


@dataclass
class SoakReport:
    started: str
    duration_s: float
    samples: list[Sample] = field(default_factory=list)
    memory: dict[str, Any] = field(default_factory=dict)
    heartbeats: dict[str, Any] = field(default_factory=dict)
    drills: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    passed: bool = False


SHORT_RUN_H = 1.0  # judged window shorter than this: the end-to-start rise decides, not the slope


def memory_verdict(
    t_s: np.ndarray, mb: np.ndarray, warmup_s: float, max_slope_mb_h: float, max_growth_mb: float
) -> dict[str, Any]:
    keep = t_s >= warmup_s
    if keep.sum() < 3:
        return {"ok": False, "why": "too few samples after the warm-up"}
    t, m = t_s[keep], mb[keep]
    slope_per_s = float(np.polyfit(t, m, 1)[0]) if np.ptp(t) > 0 else 0.0
    fifth = max(1, len(m) // 5)
    base = float(np.median(m[:fifth]))
    growth = float(m.max() - base)
    rise = float(np.median(m[-fifth:]) - base)  # where memory ends against where it started
    slope_h = slope_per_s * 3600.0
    # A run shorter than SHORT_RUN_H cannot resolve a slope in MB per hour: a garbage-collected
    # heap is a sawtooth, and over minutes the fitted slope follows its phase (a GC drop just
    # after the warm-up reads as hundreds of MB an hour). There the end-to-start rise decides.
    span_h = float(np.ptp(t)) / 3600.0
    slope_ok = slope_h <= max_slope_mb_h or (span_h < SHORT_RUN_H and rise <= max_growth_mb / 4)
    ok = slope_ok and growth <= max_growth_mb
    return {
        "ok": bool(ok),
        "slope_mb_per_h": slope_h,
        "rise_mb": rise,
        "growth_mb": growth,
        "base_mb": base,
        "max_mb": float(m.max()),
        "samples": int(keep.sum()),
    }


def run_soak(
    duration_s: float,
    sample_s: float = 60.0,
    mock_step_ms: int = 100,
    kill_every_s: float = 900.0,
    health_every_s: float = 1800.0,
    warmup_frac: float = 0.1,
    max_slope_mb_per_h: float = 1.0,
    max_growth_mb: float = 16.0,
    log_dir: Path | None = None,
    progress: bool = False,
    order_retain_s: float | None = None,
    mock_history: int | None = None,
) -> SoakReport:
    """order_retain_s and mock_history shrink the gateway's two bounded caches (finished orders,
    default 1 h; the mock venue's history, default 20,000) so that a run of minutes reaches their
    caps during the warm-up; a 48-hour run leaves the defaults."""
    sys.path.insert(0, str(REPO_ROOT / "strategy" / "tests"))
    from ares.backtest import mm_backtest as B
    from ares.core import engine as E
    from ares.core.config import load_config
    from ares.core.params import load_params
    from ares.core.paths import PARAMS_DIR
    from ares.live import protocol as P
    from ares.live.runner import LiveRunner, RunnerSettings

    rep = SoakReport(started=datetime.now(UTC).isoformat(timespec="seconds"), duration_s=duration_s)
    proc = subprocess.Popen(
        [
            "node",
            "--import",
            "tsx",
            "src/index.ts",
            "execute",
            "--venue",
            "mock",
            "--orders",
            "on",
            "--port",
            "0",
            "--mock-maker-fee",
            "0",
            "--mock-taker-fee",
            "0.001",
            "--mock-step-ms",
            str(mock_step_ms),
            *(["--order-retain-s", str(order_retain_s)] if order_retain_s is not None else []),
            *(["--mock-history", str(mock_history)] if mock_history is not None else []),
        ],
        cwd=GATEWAY,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    port: list[int] = []
    lost = [0]
    lost_reasons: list[str] = []  # the first few, for the report
    tail: list[str] = []

    def read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            tail.append(line.rstrip())
            del tail[:-50]  # bounded: a 48-hour run keeps only the last lines
            if m := re.search(r"engine link listening on [\d.]+:(\d+)", line):
                port.append(int(m.group(1)))
            # One line per event: index.ts prints "engine lost: <reason>"; the cancel-all that
            # follows ("engine lost (<reason>): ...") is the same event.
            if m := re.search(r"engine lost: (.*)", line):
                lost[0] += 1
                if len(lost_reasons) < 10:
                    lost_reasons.append(m.group(1).strip()[:200])

    threading.Thread(target=read, daemon=True).start()
    t_wait = time.monotonic()
    while not port and time.monotonic() - t_wait < 60:
        time.sleep(0.1)
    if not port:
        proc.kill()
        rep.errors.append("gateway did not start: " + " | ".join(tail[-5:]))
        return rep

    cfg = load_config()
    cfg["live"]["require_validation"] = False
    cfg["exchange"]["maker_fee_rate"] = 0.0
    cfg["risk"]["max_orders_per_min"] = 600
    cfg["quoting"]["replace_tolerance_ticks"] = 3
    params = load_params(PARAMS_DIR / "example.json")
    params["hmm"].update(sigma=[1.0, 3.0, 10.0], lam=[0.02, 0.2, 2.0], muJ=[0.0, 0.0, -5.0], sigJ=[2.0, 5.0, 15.0])
    params["fills"] = {"k": [100.0, 100.0, 100.0], "A": [1.5, 1.0, 0.5]}
    params["quoting"].update(gamma=0.001, tau_s=1.0)
    params["risk"].update(q_max=0.01, max_notional=1e9, daily_loss=1e9, max_drawdown=0.99)
    runner = LiveRunner(E.Library(), cfg, params, B.load_sim_config(), RunnerSettings(log_dir=log_dir))
    stop = threading.Event()

    def serve() -> None:
        try:
            with P.LinkClient("127.0.0.1", port[0]) as link:
                runner.run(link, stop)
        except Exception as exc:
            rep.errors.append(f"runner: {exc!r}")

    th = threading.Thread(target=serve, daemon=True)
    t0 = time.monotonic()
    th.start()
    drills = {"kills": 0, "resumes": 0, "health_alarms": 0}
    next_sample = t0
    next_kill = t0 + kill_every_s
    next_health = t0 + health_every_s
    pending: list[tuple[float, str]] = []
    pid_self = os.getpid()
    try:
        while (now := time.monotonic()) - t0 < duration_s and th.is_alive():
            if now >= next_kill:
                runner.kill("soak drill")
                drills["kills"] += 1
                pending.append((now + min(10.0, kill_every_s / 3), "resume"))
                next_kill += kill_every_s
            if now >= next_health:
                runner.set_alarm("hmm_cusum", True)
                drills["health_alarms"] += 1
                pending.append((now + min(10.0, health_every_s / 3), "clear"))
                next_health += health_every_s
            for item in [p for p in pending if p[0] <= now]:
                pending.remove(item)
                if item[1] == "clear":
                    runner.set_alarm("hmm_cusum", False)
                runner.resume()  # a red day can latch a stop; the operator resumes after each drill
                drills["resumes"] += 1
            if now >= next_sample:
                st = runner.state()
                c = runner.metrics.counters
                rep.samples.append(
                    Sample(
                        t_s=now - t0,
                        engine_rss_mb=rss_bytes(pid_self) / 2**20,
                        gateway_rss_mb=rss_bytes(proc.pid) / 2**20,
                        decisions=int(c.get("decisions", 0)),
                        fills=int(c.get("fills", 0)),
                        heartbeats_sent=int(c.get("sent_heartbeat", 0)),
                        heartbeats_missed=int(c.get("heartbeats_missed", 0)),
                        gateway_engine_lost=lost[0],
                        open_orders=len(st["orders"]),
                        health=st["health"],
                        risk_state=st["risk_state"],
                    )
                )
                if progress:
                    s = rep.samples[-1]
                    print(
                        f"{s.t_s:9.0f}s engine {s.engine_rss_mb:7.1f} MB gateway {s.gateway_rss_mb:7.1f} MB "
                        f"decisions {s.decisions} fills {s.fills} hb {s.heartbeats_sent} missed "
                        f"{s.heartbeats_missed} lost {s.gateway_engine_lost} {s.health}/{s.risk_state}",
                        file=sys.stderr,
                        flush=True,
                    )
                next_sample += sample_s
            time.sleep(min(0.2, max(0.0, min(next_sample, next_kill, next_health) - time.monotonic())))
    finally:
        elapsed = time.monotonic() - t0
        # Count before stopping: closing the link makes the gateway report the engine lost,
        # which is the shutdown, not a failure.
        lost_during_run = lost[0]
        reasons = list(lost_reasons)
        stop.set()
        th.join(10)
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
        runner.close()

    rep.duration_s = elapsed
    rep.drills = drills
    if not rep.samples:
        rep.errors.append("no samples")
        return rep
    t = np.array([s.t_s for s in rep.samples])
    warm = max(min(120.0, 0.2 * elapsed), warmup_frac * elapsed)
    rep.memory = {
        "warmup_s": warm,
        "engine": memory_verdict(
            t, np.array([s.engine_rss_mb for s in rep.samples]), warm, max_slope_mb_per_h, max_growth_mb
        ),
        "gateway": memory_verdict(
            t, np.array([s.gateway_rss_mb for s in rep.samples]), warm, max_slope_mb_per_h, max_growth_mb
        ),
    }
    last = rep.samples[-1]
    hb_s = float(cfg["wire"]["heartbeat_s"])
    expected = int(last.t_s / hb_s)
    rep.heartbeats = {
        "sent": last.heartbeats_sent,
        "expected_at_least": int(0.9 * expected),
        "missed": last.heartbeats_missed,
        "gateway_engine_lost": lost_during_run,
        "lost_reasons": reasons,
        "ok": last.heartbeats_missed == 0 and lost_during_run == 0 and last.heartbeats_sent >= int(0.9 * expected),
    }
    rep.passed = bool(
        not rep.errors
        and rep.memory["engine"]["ok"]
        and rep.memory["gateway"]["ok"]
        and rep.heartbeats["ok"]
        and last.decisions > 0
    )
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ares.live.soak")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hours", type=float)
    g.add_argument("--minutes", type=float)
    ap.add_argument("--sample-s", type=float, default=60.0)
    ap.add_argument("--mock-step-ms", type=int, default=100)
    ap.add_argument("--kill-every-min", type=float, default=15.0)
    ap.add_argument("--health-every-min", type=float, default=30.0)
    ap.add_argument("--warmup-frac", type=float, default=0.1, help="share of the run before memory is judged")
    ap.add_argument("--max-slope-mb-per-h", type=float, default=1.0)
    ap.add_argument("--max-growth-mb", type=float, default=16.0)
    ap.add_argument("--order-retain-s", type=float, default=None, help="gateway: finished-order retention")
    ap.add_argument("--mock-history", type=int, default=None, help="mock venue: orders and trades kept")
    ap.add_argument("--report", default=None, help="JSON report path (default data/reports/soak/<start>.json)")
    args = ap.parse_args(argv)
    if not TSX.exists():
        print("gateway dependencies missing: run npm ci in gateway/", file=sys.stderr)
        return 1
    dur = args.hours * 3600 if args.hours is not None else args.minutes * 60
    rep = run_soak(
        dur,
        args.sample_s,
        args.mock_step_ms,
        args.kill_every_min * 60,
        args.health_every_min * 60,
        warmup_frac=args.warmup_frac,
        max_slope_mb_per_h=args.max_slope_mb_per_h,
        max_growth_mb=args.max_growth_mb,
        log_dir=DATA_DIR / "logs" / "soak",
        progress=True,
        order_retain_s=args.order_retain_s,
        mock_history=args.mock_history,
    )
    out = Path(args.report) if args.report else DATA_DIR / "reports" / "soak" / f"{rep.started.replace(':', '')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(rep), indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": rep.passed,
                "memory": rep.memory,
                "heartbeats": rep.heartbeats,
                "drills": rep.drills,
                "errors": rep.errors,
            },
            indent=1,
        )
    )
    print(f"report: {out}")
    return 0 if rep.passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
