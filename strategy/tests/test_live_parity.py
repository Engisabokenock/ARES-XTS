"""Live/backtest parity (M7): a recorded day fed through a mock gateway into the live loop
produces exactly the decisions ares_sim_run produces for that day.

The live side is the real thing end to end except the venue: the runner (live/runner.py)
connects over TCP, every message crosses the wire as JSON with decimal strings and is
validated on both sides, the regime stream runs step by step, and the orders go back to
a replay gateway (live/replay_gateway.py) whose exchange is the simulator inside
ares_sim_run. The comparison is byte for byte on the decision records (quotes, reasons,
plan flags, market orders and their cause, risk state) and on every order sent.
"""

import json
import threading

import numpy as np
import pytest
from test_mm_backtest import HMM, golden_params, tight_params, zero_fee_config

from ares.backtest import mm_backtest as B
from ares.core import engine as E
from ares.data.synthetic import lcg_day, synthetic_day
from ares.live import protocol as P
from ares.live.replay_gateway import ReplayGateway
from ares.live.runner import LiveRunner, RunnerSettings


def replay(library, day, params, cfg, sim, speed, tmp_path=None):
    ev, _, _ = B.day_events(day, params, library, cfg)
    run = E.sim_run(library, ev, cfg, params, sim, decisions=True)
    gw = ReplayGateway(library, cfg, sim, ev, speed=speed).start()
    settings = RunnerSettings(sync=True, capture=True, log_dir=tmp_path)
    runner = LiveRunner(library, cfg, params, sim, settings)
    errors = []

    def serve():
        try:
            with P.LinkClient("127.0.0.1", gw.port) as link:
                runner.run(link)
        except ConnectionError:
            pass  # the gateway closes the connection at the end of the day
        except Exception as exc:
            errors.append(repr(exc))

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    gw.join(900)
    th.join(30)
    runner.log.flush()
    assert not errors, errors
    assert not gw.stats.errors, gw.stats.errors
    return ev, run, runner, gw


def assert_parity(run, runner):
    live = np.frombuffer(b"".join(runner.records), dtype=E.DECISION_DTYPE)
    acts = np.frombuffer(b"".join(runner.actions), dtype=E.ACTION_DTYPE)
    assert len(live) == len(run.decisions)
    for i in range(len(live)):  # name the first difference, if any
        if live[i].tobytes() != run.decisions[i].tobytes():
            pytest.fail(f"decision {i} differs:\n live {live[i]}\n sim  {run.decisions[i]}")
    assert acts.tobytes() == run.actions.tobytes()
    assert not runner._fill_alarm, "the live fill check alarmed: the backtest has no such input"


def config_and_sim():
    cfg = B.offline_config(zero_fee_config(orders_per_min=600))
    return cfg, B.load_sim_config()


def test_recorded_day_at_ten_times_speed_gives_the_backtests_decisions(library, tmp_path):
    day, _ = synthetic_day("2026-11-10", HMM, [0.2, 0.1, 0.05], [1.5, 1.0, 0.5], hours=2 / 60, levels=10, seed=3)
    cfg, sim = config_and_sim()
    ev, run, runner, gw = replay(library, day, tight_params(), cfg, sim, speed=10.0, tmp_path=tmp_path)
    assert run.result["n_fills"] > 20 and len(run.actions) > 100  # orders, fills, cancels all exercised
    assert_parity(run, runner)
    span_s = (ev.ts_ns[-1] - ev.ts_ns[0]) * 1e-9
    assert gw.stats.wall_s >= span_s / 10.0 * 0.95  # it really was paced at 10x, not faster
    # One structured log line per decision, with its reason code.
    lines = [json.loads(x) for f in tmp_path.glob("*.jsonl") for x in f.read_text().splitlines()]
    decisions = [x for x in lines if x["kind"] == "decision"]
    assert len(decisions) == len(run.decisions)
    assert {d["reason"] for d in decisions} <= set(E.REASON_NAMES)
    assert [d["reason_code"] for d in decisions] == run.decisions["reason"].tolist()


def test_golden_day_parity_through_health_changes_and_unwinds(library):
    """The LCG golden day: the market monitors go red (health rows, pulls, health-red unwind
    market orders). Taker fees only: the wire carries a commission, never a rebate (a
    Binance spot fill's commission is never negative)."""
    day = lcg_day("2026-11-10", minutes=30, levels=3, seed=20261110)
    sim = B.load_sim_config()
    sim.update(place_latency_ms=50, cancel_latency_ms=80, report_latency_ms=20)
    cfg = B.offline_config(zero_fee_config(orders_per_min=600))
    cfg["exchange"]["maker_fee_rate"] = 0.0  # a positive maker fee makes the fee floor bind here
    cfg["exchange"]["taker_fee_rate"] = 0.0004
    ev, run, runner, _ = replay(library, day, golden_params(), cfg, sim, speed=None)
    assert (ev.kind == E.EV_HEALTH).any()
    assert run.result["n_fills"] > 20
    assert (run.decisions["reason"] == E.REASON_HEALTH_RED).any()
    assert (run.decisions["market_cause"] == E.MARKET_HEALTH_RED).any() and run.result["n_taker_fills"] > 0
    assert_parity(run, runner)


@pytest.mark.slow
def test_one_hour_day_at_ten_times_speed(library):
    day, _ = synthetic_day("2026-11-11", HMM, [0.2, 0.1, 0.05], [1.5, 1.0, 0.5], hours=1.0, levels=10, seed=11)
    cfg, sim = config_and_sim()
    _, run, runner, _ = replay(library, day, tight_params(), cfg, sim, speed=10.0)
    assert_parity(run, runner)
