"""Tuning on the validation period and the go/no-go gates on the test period (M5).

    python -m ares tune     --params <fitted file> --from D --to D   (validation days only)
    python -m ares validate --params <tuned file>  --from D --to D   (test days, touched once)

Time order is enforced, so nothing leaks backwards: tuning days must all come
after the regime model's training days (fitted_on.to), and test days after the
tuning days recorded in the tuned file.

tune
    gamma, tau, the liquidation pull threshold and the entropy widening are drawn
    by a Latin hypercube (log scale for gamma and tau). Every candidate is
    backtested on every validation day and min-max tested on the eight
    adversarial scenarios; every trial goes to the registry (SQLite), returns
    included, because N enters the deflated Sharpe ratio and the return matrix the
    probability of backtest overfitting. Hard constraints first, then the score:

      feasible   it traded and made money over the validation days (a candidate that
                 never quotes trivially loses nothing, and is worth nothing), no losing
                 validation day (the project's rule), no day beyond the daily loss
                 limit, every scenario's must-hold rules
      score      min(J over the validation days, worst scenario J): J is the
                 CVaR-penalised objective with weights fixed before tuning starts

    The best feasible candidate becomes a new parameter version (validation still
    pending). If no candidate is feasible nothing is written: the honest answer.

validate
    Gate 1 (backtest, README section 17): positive after fees; Sharpe above 2 on
    one-minute returns (annualised); max drawdown inside the limit; the profit not
    from one day; DSR above 0.95 with N = every tuning trial; PBO below 0.2 from
    the tuning trials' returns. Plus the project's rule: no losing test day.
    Gate 2 (stress): on every test day, all eight scenarios keep their must-hold
    rules (loss inside the daily limit, inventory inside the cap, no taker fill in
    a blown-out book, no fill while disconnected, stale-quote cost under budget).

    The run is logged to the registry and the HTML report is rendered from that
    record alone (`python -m ares report` regenerates it byte for byte). When both
    gates pass, the frozen parameter file (validation block filled in) and the
    report are archived together under data/archive/<version>/ with checksums.

None of this can promise a future without losses: markets gap through any quote
and venues fail. What it does promise is that a parameter set that lost money on
any day it had never seen, or broke any stress rule, is never frozen; and live,
the C++ risk manager stops the day at the daily loss limit whatever happens.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import qmc

from ares.backtest import mm_backtest as B
from ares.control.objective import ObjectiveWeights, loss_limit, no_loss, objective
from ares.core.config import load_config
from ares.core.engine import Library
from ares.core.params import load_params, next_version_path, write_params
from ares.core.paths import DATA_DIR, PARAMS_DIR, REPO_ROOT
from ares.data.observations import day_paths
from ares.data.store import load
from ares.simulation.minmax import minmax, minute_pnl
from ares.validation import dsr as DSR
from ares.validation.pbo import pbo_cscv
from ares.validation.registry import TrialRegistry

MINUTES_PER_YEAR = 525_600
SPACE = {  # name: (low, high, log scale)
    "gamma": (1e-3, 1.0, True),
    "tau_s": (1.0, 300.0, True),
    "pull_liquidation": (0.3, 0.9, False),
    "entropy_widen": (0.0, 2.0, False),
}


@dataclass
class Gates:
    sharpe_min: float = 2.0
    dsr_min: float = 0.95
    pbo_max: float = 0.2
    no_losing_day: bool = True


@dataclass
class TuneSettings:
    params: Path
    date_from: str
    date_to: str
    symbol: str = "BTCUSDT"
    clean_dir: Path | None = None
    params_dir: Path | None = None
    registry: Path | None = None
    n_trials: int = 32
    seed: int = 0
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    config: dict[str, Any] | None = None
    sim: dict[str, Any] | None = None
    release_date: str | None = None
    verbose: bool = True


@dataclass
class ValidateSettings:
    params: Path
    date_from: str
    date_to: str
    symbol: str = "BTCUSDT"
    clean_dir: Path | None = None
    params_dir: Path | None = None
    registry: Path | None = None
    report_dir: Path | None = None
    archive_dir: Path | None = None
    seed: int = 0
    gates: Gates = field(default_factory=Gates)
    config: dict[str, Any] | None = None
    sim: dict[str, Any] | None = None
    release_date: str | None = None
    verbose: bool = True


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, flush=True)


def default_registry() -> Path:
    return DATA_DIR / "registry.sqlite"


def _days(date_from: str, date_to: str, symbol: str, clean_dir: Path | None) -> list[tuple[str, dict[str, np.ndarray]]]:
    paths = day_paths(date_from, date_to, symbol, clean_dir)
    if not paths:
        raise FileNotFoundError(f"no daily files for {symbol} from {date_from} to {date_to}")
    return [(p.stem, load(p)) for p in paths]


def _after(day: str, bound: str | None, what: str) -> None:
    if bound is not None and _date.fromisoformat(day) <= _date.fromisoformat(bound):
        raise ValueError(f"{what}: {day} is not after {bound}; the periods must not overlap (no look-ahead)")


@dataclass
class DayRun:
    date: str
    pnl: float
    fees: float
    max_drawdown: float
    killed: bool
    minute_pnl: np.ndarray
    minute_q: np.ndarray
    fills: int


def run_days(
    days: list[tuple[str, dict[str, np.ndarray]]],
    params: dict[str, Any],
    config: dict[str, Any],
    sim: dict[str, Any],
    lib: Library,
) -> list[DayRun]:
    out = []
    for d, arrays in days:
        res = B.backtest_arrays(arrays, params, config, sim, lib)
        r = res.run.result
        mp, mq = minute_pnl(res.run.equity)
        out.append(
            DayRun(d, float(r["pnl_usdt"]), float(r["fees_usdt"]), float(r["max_drawdown"]), bool(r["killed"]), mp, mq,
                   int(r["n_fills"]))
        )  # fmt: skip
    return out


def settings_hash(config: dict[str, Any], sim: dict[str, Any]) -> str:
    """Fingerprint of the operational config and simulator settings (fees, limits, latency)."""
    text = json.dumps({"config": config, "sim": sim}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std(ddof=1)) if len(x) > 1 and x.std(ddof=1) > 0 else 0.0


def candidates(n: int, seed: int) -> list[dict[str, float]]:
    """n points of the search space from a scrambled Latin hypercube."""
    u = qmc.LatinHypercube(d=len(SPACE), seed=seed).random(n)
    out = []
    for row in u:
        c = {}
        for (name, (lo, hi, log)), x in zip(SPACE.items(), row, strict=True):
            c[name] = (
                float(10 ** (math.log10(lo) + x * (math.log10(hi) - math.log10(lo))))
                if log
                else float(lo + x * (hi - lo))
            )
        out.append(c)
    return out


def _with_quoting(params: dict[str, Any], c: dict[str, float]) -> dict[str, Any]:
    p = json.loads(json.dumps(params))
    p["quoting"].update(c)
    return p


# ---------------------------------------------------------------- tune


@dataclass
class TuneOutcome:
    experiment: str
    trials: list[dict[str, Any]]
    best: dict[str, Any] | None
    params_path: Path | None


def run_tune(s: TuneSettings) -> TuneOutcome:
    base = load_params(s.params)
    days = _days(s.date_from, s.date_to, s.symbol, s.clean_dir)
    _after(s.date_from, base["fitted_on"]["to"], "tuning window start")
    cfg = B.offline_config(s.config if s.config is not None else load_config())
    sim = s.sim if s.sim is not None else B.load_sim_config()
    lib = Library()
    reg = TrialRegistry(s.registry or default_registry())
    experiment = f"tune:{base['version']}:{days[0][0]}:{days[-1][0]}"
    limit = float(base["risk"]["daily_loss"])
    scen_day = max(days, key=lambda d: float(np.nanstd(np.diff(np.log(B._mid_series(d[1])[1])))))  # most volatile
    _log(s.verbose, f"tuning {s.n_trials} candidates on {len(days)} validation day(s); scenarios on {scen_day[0]}")
    trials = []
    for i, c in enumerate(candidates(s.n_trials, s.seed)):
        p = _with_quoting(base, c)
        runs = run_days(days, p, cfg, sim, lib)
        daily = np.array([r.pnl for r in runs])
        mp = np.concatenate([r.minute_pnl for r in runs])
        mq = np.concatenate([r.minute_q for r in runs])
        fees = float(sum(r.fees for r in runs))
        J = objective(mp, mq, fees, s.weights)
        mm = minmax(scen_day[1], p, cfg, sim, lib, s.weights, seed=s.seed)
        nl, ll = no_loss(daily), loss_limit(daily, limit)
        n_fills = int(sum(r.fills for r in runs))
        active = n_fills > 0 and float(daily.sum()) > 0.0
        feasible = active and nl.ok and ll.ok and mm.all_hold
        score = min(J.value, mm.score)
        rec = {
            "trial": i,
            "daily_pnl": daily.tolist(),
            "total_pnl": float(daily.sum()),
            "fees": fees,
            "objective": J.as_dict(),
            "minmax_score": mm.score,
            "scenarios_hold": mm.all_hold,
            "worst_scenario": mm.worst.name,
            "failed_rules": [f"{r.name}:{k}" for r in mm.results for k, v in r.must_hold.items() if not v],
            "no_loss": nl.ok,
            "loss_limit": ll.ok,
            "active": active,
            "fills": n_fills,
            "feasible": feasible,
            "score": score,
            "sharpe_annualised": _sharpe(mp) * math.sqrt(MINUTES_PER_YEAR),
        }
        tid = reg.log(experiment, c, _sharpe(mp), returns=mp, **rec)
        rec["id"], rec["config"] = tid, c
        trials.append(rec)
        _log(
            s.verbose,
            f"  trial {i:3d}  gamma {c['gamma']:.4g} tau {c['tau_s']:.4g} pull {c['pull_liquidation']:.2f} "
            f"H {c['entropy_widen']:.2f}  pnl {daily.sum():+.4f}  worst {mm.score:+.4g}  {'feasible' if feasible else '-'}",
        )
    feas = [t for t in trials if t["feasible"]]
    if not feas:
        _log(
            s.verbose,
            "no candidate kept every rule (traded at a profit, no losing day, loss limit, scenario rules): nothing written",
        )
        return TuneOutcome(experiment, trials, None, None)
    best = max(feas, key=lambda t: (t["score"], t["total_pnl"]))
    doc = _with_quoting(base, best["config"])
    fit = dict(doc.get("fit", {}))
    fit["tuning"] = {
        "window": {"from": days[0][0], "to": days[-1][0]},
        "registry": str(s.registry or default_registry()),
        "experiment": experiment,
        "n_trials": len(trials),
        "n_feasible": len(feas),
        "best_trial_id": best["id"],
        "objective_weights": vars(s.weights),
        "space": {k: list(v) for k, v in SPACE.items()},
        "from_params": base["version"],
        "settings_sha256": settings_hash(cfg, sim),
    }
    doc["fit"] = fit
    doc["validation"] = {"report": "pending: python -m ares validate", "dsr": 0.0, "pbo": 1.0}
    release = s.release_date or days[-1][0]
    path = write_params(doc, release, s.params_dir or PARAMS_DIR)
    _log(s.verbose, f"best trial {best['id']} (score {best['score']:.6g}); wrote {path}")
    return TuneOutcome(experiment, trials, best, path)


# ---------------------------------------------------------------- validate


def _blocks_for(T: int) -> int:
    """An even number of CSCV blocks with at least 5 observations each (16 at most)."""
    b = min(16, T // 5)
    return b - (b % 2) if b >= 2 else 0


def gate_report(
    runs: list[DayRun],
    stress: list[dict[str, Any]],
    trial_sharpes: np.ndarray,
    trial_returns: np.ndarray,
    params: dict[str, Any],
    gates: Gates,
) -> dict[str, Any]:
    daily = np.array([r.pnl for r in runs])
    mp = np.concatenate([r.minute_pnl for r in runs]) if runs else np.zeros(0)
    total = float(daily.sum())
    sr_min = _sharpe(mp)
    sr_ann = sr_min * math.sqrt(MINUTES_PER_YEAR)
    max_dd = max((r.max_drawdown for r in runs), default=0.0)
    without_best = total - float(daily.max()) if len(daily) else 0.0
    dsr = DSR.deflated_sharpe(mp, trial_sharpes) if len(mp) > 2 and mp.std(ddof=1) > 0 and len(trial_sharpes) else 0.0
    nb = _blocks_for(trial_returns.shape[0]) if trial_returns.size else 0
    pbo = pbo_cscv(trial_returns, nb)[0] if nb and trial_returns.shape[1] >= 2 else 1.0
    g1 = {
        "positive_after_fees": total > 0,
        "sharpe_above_min": sr_ann > gates.sharpe_min,
        "drawdown_inside_limit": max_dd < float(params["risk"]["max_drawdown"]),
        "profit_not_from_one_day": without_best > 0 if len(daily) > 1 else False,
        "dsr_above_min": dsr > gates.dsr_min,
        "pbo_below_max": pbo < gates.pbo_max,
    }
    if gates.no_losing_day:
        g1["no_losing_day"] = bool(no_loss(daily).ok)
    g2 = {
        "scenarios_hold_every_day": all(d["all_hold"] for d in stress) if stress else False,
        "loss_under_daily_limit_every_day": bool(loss_limit(daily, float(params["risk"]["daily_loss"])).ok),
    }
    return {
        "daily_pnl": daily.tolist(),
        "total_pnl": total,
        "sharpe_per_minute": sr_min,
        "sharpe_annualised": sr_ann,
        "max_drawdown": max_dd,
        "profit_without_best_day": without_best,
        "dsr": float(dsr),
        "pbo": float(pbo),
        "pbo_blocks": nb,
        "n_trials": int(len(trial_sharpes)),
        "gate1": {k: bool(v) for k, v in g1.items()},
        "gate2": {k: bool(v) for k, v in g2.items()},
        "passed": bool(all(g1.values()) and all(g2.values())),
    }


@dataclass
class ValidateOutcome:
    run_id: int
    passed: bool
    report: Path
    frozen: Path | None
    archive: Path | None
    record: dict[str, Any]


def run_validate(s: ValidateSettings) -> ValidateOutcome:
    from ares.validation.report import render_html

    params = load_params(s.params)
    tuning = params.get("fit", {}).get("tuning")
    if not tuning:
        raise ValueError(f"{s.params} has no fit.tuning block: tune it first (python -m ares tune)")
    days = _days(s.date_from, s.date_to, s.symbol, s.clean_dir)
    _after(s.date_from, params["fitted_on"]["to"], "test window start")
    _after(s.date_from, tuning["window"]["to"], "test window start")
    cfg = B.offline_config(s.config if s.config is not None else load_config())
    sim = s.sim if s.sim is not None else B.load_sim_config()
    if tuning.get("settings_sha256") not in (None, settings_hash(cfg, sim)):
        raise ValueError(
            "the config or simulator settings differ from the ones the tuning used (fees, limits, latency): "
            "the test period must be judged under the same conditions; pass the same --config and --sim"
        )
    lib = Library()
    reg = TrialRegistry(s.registry or Path(tuning["registry"]))
    sharpes = reg.sharpes(tuning["experiment"])
    _, matrix = reg.returns_matrix(tuning["experiment"])
    if len(sharpes) == 0:
        raise ValueError(f"registry {reg.path} has no trials of {tuning['experiment']}")
    _log(s.verbose, f"validating {params['version']} on {len(days)} test day(s); N = {len(sharpes)} tuning trials")
    runs = run_days(days, params, cfg, sim, lib)
    stress = []
    for i, (d, arrays) in enumerate(days):
        mm = minmax(arrays, params, cfg, sim, lib, seed=s.seed + i)
        stress.append({"date": d, **mm.as_dict()})
        _log(
            s.verbose,
            f"  {d}: pnl {runs[i].pnl:+.6f} USDT; scenarios {'hold' if mm.all_hold else 'BROKEN'} (worst {mm.worst.name})",
        )
    gates = gate_report(runs, stress, sharpes, matrix, params, s.gates)
    metrics = {
        "kind": "validation",
        "params_version": params["version"],
        "params": params,
        "window": {"from": days[0][0], "to": days[-1][0]},
        "tuning": tuning,
        "days": [
            {
                "date": r.date,
                "pnl": r.pnl,
                "fees": r.fees,
                "max_drawdown": r.max_drawdown,
                "killed": r.killed,
                "fills": r.fills,
            }
            for r in runs
        ],  # fmt: skip
        "stress": stress,
        "gates_config": vars(s.gates),
        **gates,
    }
    mp = np.concatenate([r.minute_pnl for r in runs])
    run_id = reg.log(f"validate:{params['version']}", {"params_version": params["version"]}, gates["sharpe_per_minute"],
                     returns=mp, **metrics)  # fmt: skip
    record = reg.get(run_id)
    html = render_html(record)
    report_dir = s.report_dir or DATA_DIR / "reports" / "validation"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / f"{params['version']}_run{run_id}.html"
    report.write_text(html, encoding="utf-8", newline="\n")
    _log(
        s.verbose,
        f"gate 1 {'PASS' if all(gates['gate1'].values()) else 'FAIL'}, gate 2 {'PASS' if all(gates['gate2'].values()) else 'FAIL'}; report {report}",
    )
    if not gates["passed"]:
        failed = [k for k, v in {**gates["gate1"], **gates["gate2"]}.items() if not v]
        _log(s.verbose, f"not frozen: {', '.join(failed)}")
        return ValidateOutcome(run_id, False, report, None, None, record)

    # Freeze: the validation block gets the real numbers; the file and the report are archived together.
    release = s.release_date or days[-1][0]
    params_dir = s.params_dir or PARAMS_DIR
    version = next_version_path(release, params_dir).stem
    archive = (s.archive_dir or DATA_DIR / "archive") / version
    doc = json.loads(json.dumps(params))
    rel = archive / "report.html"
    doc["validation"] = {
        "report": rel.relative_to(REPO_ROOT).as_posix() if rel.is_relative_to(REPO_ROOT) else str(rel),
        "dsr": gates["dsr"],
        "pbo": gates["pbo"],
    }
    doc.setdefault("fit", {})["frozen"] = {
        "for": "testnet",
        "validation_run": run_id,
        "registry": str(reg.path),
        "test_window": metrics["window"],
        "from_params": params["version"],
    }
    path = write_params(doc, release, params_dir)
    archive.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, archive / "params.json")
    (archive / "report.html").write_text(html, encoding="utf-8", newline="\n")
    (archive / "validation_run.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    manifest = {
        name: hashlib.sha256((archive / name).read_bytes()).hexdigest()
        for name in ("params.json", "report.html", "validation_run.json")
    }
    (archive / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    _log(s.verbose, f"frozen for testnet: {path}; archived in {archive}")
    return ValidateOutcome(run_id, True, report, path, archive, record)
