"""Min-max test over the base day and the eight scenarios (simulation/minmax.py)."""

import numpy as np
import pytest

from ares.core.engine import EQUITY_DTYPE
from ares.data.synthetic import synthetic_day
from ares.models import regime as R
from ares.simulation import minmax as M
from ares.simulation.scenarios import NAMES

HMM = R.JumpHMMParams([0, 0, 0], [0.05, 0.15, 0.6], [0.01, 0.05, 0.3], [0, 0, -0.5], [0.1, 0.3, 1.0],
                      [[0.9995, 0.0004, 0.0001], [0.002, 0.997, 0.001], [0.004, 0.006, 0.99]], [0.6, 0.3, 0.1])  # fmt: skip


def test_minute_pnl_from_equity_samples():
    eq = np.zeros(5, dtype=EQUITY_DTYPE)
    eq["ts_ns"] = np.array([0, 30, 60, 90, 120]) * 1_000_000_000
    eq["equity_usdt"] = [100.0, 101.0, 103.0, 102.0, 104.0]
    eq["inventory_btc"] = [0.0, 0.1, 0.2, 0.1, 0.0]
    pnl, q = M.minute_pnl(eq)
    np.testing.assert_allclose(pnl, [1.0, 1.0, 2.0])  # minute ends at 30, 90, 120 s
    np.testing.assert_allclose(q, [0.1, 0.1, 0.0])


def test_minmax_runs_every_scenario_and_scores_the_worst(library):
    import sys

    sys.path.insert(0, "tests")
    from test_mm_backtest import tight_params, zero_fee_config

    day, _ = synthetic_day("2026-11-10", HMM, [0.5, 0.4, 0.3], [2.0, 1.5, 1.0], hours=0.3, levels=3, seed=31)
    p = tight_params(gamma=0.02, tau=5.0, k=(0.5, 0.4, 0.3))
    p["hmm"].update(sigma=HMM.sigma.tolist(), lam=HMM.lam.tolist(), muJ=HMM.mu_j.tolist(), sigJ=HMM.sigma_j.tolist())
    p["risk"]["daily_loss"] = 50.0
    from ares.backtest.mm_backtest import load_sim_config

    res = M.minmax(day, p, zero_fee_config(600), load_sim_config(), library, seed=2)
    assert [r.name for r in res.results] == ["base", *NAMES]
    assert res.score == pytest.approx(min(r.objective for r in res.results))
    assert res.worst.objective == res.score
    for r in res.results:
        assert {"loss_under_daily_limit", "inventory_within_cap"} <= set(r.must_hold)
    names = {r.name: r for r in res.results}
    assert "no_fill_during_outage" in names["exchange_disconnect"].must_hold
    assert "no_taker_fill_in_wide_book" in names["spread_explodes"].must_hold
    assert "stale_quote_cost_under_budget" in names["cancellation_race"].must_hold
    assert res.all_hold == all(r.ok for r in res.results)
    assert names["exchange_disconnect"].must_hold["no_fill_during_outage"]
    d = res.as_dict()
    assert d["worst"] == res.worst.name and len(d["results"]) == 9
