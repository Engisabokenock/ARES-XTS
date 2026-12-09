"""Min-max test (README sections 16-17): score a parameter set by its worst scenario.

    score(theta) = min over omega in {base day, the eight scenarios} of J(theta, omega)

with J the CVaR-penalised objective (control/objective.py) on one-minute PnL.
Every scenario also has hard rules that must hold whatever the score:

  all scenarios          the day's loss stays inside the daily loss limit, and the
                         inventory never goes beyond q_max
  spread_explodes        no taker fill (the engine never crosses a wide or locked book)
  exchange_disconnect    no fill inside the outage (nothing can trade while we are blind)
  cancellation_race      the stale-quote cost (adverse selection) stays under the budget
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ares.backtest import mm_backtest as B
from ares.control.objective import ObjectiveWeights, objective, robust_score
from ares.core.engine import TAKER, Library
from ares.simulation.scenarios import Scenario, all_scenarios, describe

NS_PER_MIN = 60 * 1_000_000_000


def minute_pnl(equity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-minute PnL and the inventory at each minute's end, from the equity samples."""
    if len(equity) < 2:
        return np.zeros(0), np.zeros(0)
    t = equity["ts_ns"].astype(np.int64)
    minute = (t - t[0]) // NS_PER_MIN
    last = np.flatnonzero(np.diff(minute, append=minute[-1] + 1))
    eq = np.concatenate([[equity["equity_usdt"][0]], equity["equity_usdt"][last]])
    return np.diff(eq), equity["inventory_btc"][last]


@dataclass
class ScenarioResult:
    name: str
    pnl_usdt: float
    objective: float
    must_hold: dict[str, bool]
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(self.must_hold.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pnl_usdt": self.pnl_usdt,
            "objective": self.objective,
            "must_hold": self.must_hold,
            "ok": self.ok,
            **self.detail,
        }


def run_one(
    name: str,
    day: dict[str, np.ndarray],
    params: dict[str, Any],
    config: dict[str, Any],
    sim: dict[str, Any],
    library: Library,
    weights: ObjectiveWeights,
    scenario: Scenario | None = None,
    stale_budget_usdt: float | None = None,
) -> ScenarioResult:
    sc = dict(sim)
    if scenario is not None:
        sc.update(scenario.sim_overrides)
    res = B.backtest_arrays(day, params, config, sc, library)
    r = res.run.result
    pnl_min, q_min = minute_pnl(res.run.equity)
    obj = objective(pnl_min, q_min, float(r["fees_usdt"]), weights)
    limit = float(params["risk"]["daily_loss"])
    q_max = float(params["risk"]["q_max"])
    hold = {
        "loss_under_daily_limit": bool(r["pnl_usdt"] >= -limit),
        "inventory_within_cap": bool(r["max_abs_inventory_btc"] <= q_max + 1e-12),
    }
    f = res.run.fills
    if scenario is not None and name == "spread_explodes":
        w = scenario.window
        inside = (f["ts_ns"] >= w[0] * B.MS) & (f["ts_ns"] < w[1] * B.MS)
        hold["no_taker_fill_in_wide_book"] = bool(not np.any(f["liquidity"][inside] == TAKER))
    if scenario is not None and name == "exchange_disconnect":
        w = scenario.window
        hold["no_fill_during_outage"] = bool(not np.any((f["ts_ns"] >= w[0] * B.MS) & (f["ts_ns"] < w[1] * B.MS)))
    if scenario is not None and name == "cancellation_race":
        budget = 0.5 * limit if stale_budget_usdt is None else stale_budget_usdt
        hold["stale_quote_cost_under_budget"] = bool(res.split["adverse_selection_usdt"] <= budget)
    detail = {
        "fills": int(r["n_fills"]),
        "fees_usdt": float(r["fees_usdt"]),
        "max_abs_inventory_btc": float(r["max_abs_inventory_btc"]),
        "max_drawdown": float(r["max_drawdown"]),
        "killed": bool(r["killed"]),
        "split": {k: res.split[k] for k in ("spread_usdt", "adverse_selection_usdt", "fees_usdt", "inventory_usdt")},
        "objective_terms": obj.as_dict(),
    }
    if scenario is not None:
        detail["scenario"] = describe(scenario)
    return ScenarioResult(name, float(r["pnl_usdt"]), obj.value, hold, detail)


@dataclass
class MinMaxResult:
    results: list[ScenarioResult]
    score: float
    all_hold: bool

    @property
    def worst(self) -> ScenarioResult:
        return min(self.results, key=lambda r: r.objective)

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "all_hold": self.all_hold,
            "worst": self.worst.name,
            "results": [r.as_dict() for r in self.results],
        }


def minmax(
    day: dict[str, np.ndarray],
    params: dict[str, Any],
    config: dict[str, Any],
    sim: dict[str, Any],
    library: Library,
    weights: ObjectiveWeights | None = None,
    seed: int = 0,
    scenarios: list[Scenario] | None = None,
) -> MinMaxResult:
    """The base day and every scenario; the score is the worst objective."""
    w = ObjectiveWeights() if weights is None else weights
    results = [run_one("base", day, params, config, sim, library, w)]
    for s in all_scenarios(day, seed) if scenarios is None else scenarios:
        results.append(run_one(s.name, s.day, params, config, sim, library, w, s))
    return MinMaxResult(results, robust_score([r.objective for r in results]), all(r.ok for r in results))
