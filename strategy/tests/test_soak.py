"""Soak test (M7): the memory verdict, the memory probe, and a short soak of the full stack.

The exit gate is `python -m ares.live.soak --hours 48` (flat memory, no missed heartbeat);
the slow test here runs the same code for a few minutes with the mock market ten times
faster than real time, drills included.
"""

import os
import shutil

import numpy as np
import pytest

from ares.live.soak import TSX, memory_verdict, rss_bytes, run_soak


def test_memory_probe_reads_this_process():
    assert rss_bytes(os.getpid()) > 10 * 2**20


def test_memory_verdict():
    t = np.arange(0.0, 3600.0 * 48, 60.0)
    flat = 100.0 + 0.3 * np.sin(t / 500.0)
    assert memory_verdict(t, flat, 3600.0 * 4.8, 1.0, 16.0)["ok"]
    leak = 100.0 + t / 3600.0 * 2.0  # 2 MB an hour
    v = memory_verdict(t, leak, 3600.0 * 4.8, 1.0, 16.0)
    assert not v["ok"] and v["slope_mb_per_h"] == pytest.approx(2.0, rel=1e-6)
    warm = np.where(t < 3600.0, 50.0 + t / 3600.0 * 50.0, 100.0)  # grows while warming up, then flat
    assert memory_verdict(t, warm, 3600.0 * 4.8, 1.0, 16.0)["ok"]
    step = flat + np.where(t > 3600.0 * 30, 20.0, 0.0)  # a 20 MB jump late in the run
    assert not memory_verdict(t, step, 3600.0 * 4.8, 1.0, 16.0)["ok"]
    assert not memory_verdict(t[:2], flat[:2], 0.0, 1.0, 16.0)["ok"]


def test_memory_verdict_on_a_short_run_judges_the_rise_not_the_slope():
    # A V8 heap over a few minutes: high, a 12 MB GC drop, then a climb back to about the start.
    t = np.arange(90.0, 181.0, 5.0)
    saw = np.where(t < 110.0, 140.0, 128.0 + (t - 110.0) * 0.18)
    v = memory_verdict(t, saw, 90.0, 1.0, 16.0)
    assert v["slope_mb_per_h"] > 50.0  # the fitted slope says "leak" (limit 1 MB/h); the run says flat
    assert v["ok"] and abs(v["rise_mb"]) < 4.0
    # A real short-run leak still fails: 8 MB higher at the end than at the start.
    leak = 128.0 + (t - 90.0) * (8.0 / 90.0)
    v = memory_verdict(t, leak, 90.0, 1.0, 16.0)
    assert not v["ok"] and v["rise_mb"] > 4.0
    # From an hour on, the slope decides even when the end lands near the start.
    t_long = np.arange(0.0, 7200.0, 60.0)
    creep = 100.0 + t_long / 3600.0 * 3.0
    assert not memory_verdict(t_long, creep, 0.0, 1.0, 16.0)["ok"]


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("node") is None or not TSX.exists(), reason="node or gateway dependencies missing")
def test_short_soak_keeps_memory_flat_and_misses_no_heartbeat(tmp_path):
    # Small gateway caches (finished orders, mock venue history) so they fill during the
    # 90 s warm-up: at their defaults (1 h, 20,000) they would still be growing at the end.
    rep = run_soak(
        180.0,
        sample_s=5.0,
        mock_step_ms=10,
        kill_every_s=45.0,
        health_every_s=80.0,
        warmup_frac=0.5,
        log_dir=tmp_path,
        order_retain_s=20.0,
        mock_history=500,
    )
    assert not rep.errors, rep.errors
    assert rep.heartbeats["ok"], rep.heartbeats
    assert rep.memory["engine"]["ok"], rep.memory
    assert rep.memory["gateway"]["ok"], rep.memory
    assert rep.drills["kills"] >= 3 and rep.drills["health_alarms"] >= 2
    assert rep.samples[-1].fills > 0 and rep.passed
