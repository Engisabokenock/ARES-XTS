"""Parameter file v1: fit the regime model and the fill curves on recorded days.

    python -m ares fit --from 2026-11-09 --to 2026-12-02

Steps (README sections 5, 10 and 17):

 1. Load every daily file in the window; build 100 ms microprice returns per
    continuous stretch, taker orders with their reach, and the marked
    high-volatility windows (data/observations.py).
 2. Split by time: the last `holdout` days are never used for fitting; they
    judge the number of states and validate the model (with one day, the last
    30% of its stretches).
 3. Choose K in {2, 3, 4} by out-of-sample likelihood on the held-out days,
    fitting each candidate on a sample of the training days (contiguous
    one-hour blocks spread evenly over the window).
 4. Identifiability: 20 starts (the default and 19 random) on the same sample
    must agree: those reaching the best likelihood are counted and their
    volatilities compared.
 5. Final fit of the chosen K on every training stretch, warm-started from
    the best of the starts.
 6. k and A per regime from the training days' taker orders, weighted by the
    smoothed regime probabilities (models/fills.py).
 7. Crash test: on every marked high-volatility window, the causal filter must
    put the most violent state above the pull threshold within the window.
 8. Gates (historical validation), the parameter file (config/params/
    <date>_v<N>.json, never overwritten) and the regime report
    (data/reports/params/<version>.md and .json).

Fitted numbers only: gamma, tau, the pull threshold and the risk limits are a
policy, carried over from an earlier parameter file (--policy-from). The
validation block is left failing (dsr 0, pbo 1) until the backtest gates of
README section 17 have run, so the live loop refuses the file while the
backtester, research tools and both engines load it.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ares.core.params import load_params, next_version_path, write_params
from ares.core.paths import DATA_DIR, PARAMS_DIR, REPO_ROOT
from ares.data.observations import DT_MS, DayObs, day_paths, load_day_obs
from ares.models import fills as F
from ares.models import regime as R
from ares.models.entropy import normalized_entropy

LABELS = {
    2: ["calm", "violent"],
    3: ["calm", "volatile", "liquidation"],
    4: ["calm", "normal", "volatile", "liquidation"],
}


@dataclass
class FitSettings:
    date_from: str
    date_to: str
    symbol: str = "BTCUSDT"
    clean_dir: Path | None = None
    params_dir: Path | None = None
    report_dir: Path | None = None
    release_date: str | None = None  # names the file; today (UTC) by default
    candidates: tuple[int, ...] = (2, 3, 4)
    n_starts: int = 20
    holdout_days: int | None = None  # default: a quarter of the days, at least one when there are two
    sample_hours: float = 24.0
    block_minutes: float = 60.0
    max_iter: int = 200
    final_max_iter: int = 100
    tick: float = 0.01
    seed: int = 0
    policy_from: Path | None = None
    min_detect_share: float = 0.8
    verbose: bool = True


@dataclass
class FitOutcome:
    params_path: Path
    report_md: Path
    report_json: Path
    params: dict[str, Any]
    report: dict[str, Any]
    passed: bool = False
    gates: dict[str, bool] = field(default_factory=dict)


def _log(s: FitSettings, msg: str) -> None:
    if s.verbose:
        print(msg, flush=True)


def split_days(
    days: list[DayObs], holdout: int | None
) -> tuple[list[np.ndarray], list[np.ndarray], list[str], list[str]]:
    """Training and held-out sequences by time; dates of each."""
    if len(days) >= 2:
        h = max(1, len(days) // 4) if holdout is None else holdout
        h = min(max(h, 1), len(days) - 1)
        tr, te = days[:-h], days[-h:]
        return (
            [x for d in tr for x in d.sequences],
            [x for d in te for x in d.sequences],
            [d.date for d in tr],
            [d.date for d in te],
        )
    seqs = days[0].sequences
    n = sum(map(len, seqs))
    cut, acc, train, test = 0.7 * n, 0, [], []
    for x in seqs:
        if acc + len(x) <= cut:
            train.append(x)
        elif acc >= cut:
            test.append(x)
        else:
            k = int(cut - acc)
            train.append(x[:k])
            test.append(x[k:])
        acc += len(x)
    return [x for x in train if len(x)], [x for x in test if len(x)], [days[0].date], [days[0].date]


def sample_blocks(seqs: list[np.ndarray], hours: float, block_minutes: float, dt_s: float) -> list[np.ndarray]:
    """Contiguous blocks spread evenly over the sequences, about `hours` in total."""
    blk = max(1, int(block_minutes * 60 / dt_s))
    blocks = [x[i : i + blk] for x in seqs for i in range(0, len(x), blk)]
    blocks = [b for b in blocks if len(b) >= blk // 4]
    want = max(1, int(hours * 3600 / (block_minutes * 60)))
    if len(blocks) <= want:
        return blocks
    idx = np.unique(np.linspace(0, len(blocks) - 1, want).round().astype(int))
    return [blocks[i] for i in idx]


def _posteriors(day: DayObs, p: R.JumpHMMParams, smoothed: bool) -> tuple[np.ndarray, np.ndarray]:
    """Regime probabilities at each grid time of a day's stretches (smoothed or causal) and those times."""
    ts, gs = [], []
    for seg in day.segments:
        q = p.copy(pi0=p.stationary())
        g = R.forward_backward(seg.x_bps, q)[0] if smoothed else R.forward_filter(seg.x_bps, q)[0]
        ts.append(seg.t_ms[1:])
        gs.append(g)
    if not ts:
        return np.zeros(0, np.int64), np.zeros((0, p.n_states))
    return np.concatenate(ts), np.concatenate(gs)


def fit_fills(days: list[DayObs], p: R.JumpHMMParams, tick: float) -> list[F.IntensityFit]:
    reach, probs, exposure = [], [], np.zeros(p.n_states)
    dt = DT_MS / 1000.0
    for d in days:
        t, g = _posteriors(d, p, smoothed=True)
        if len(t) == 0:
            continue
        exposure += g.sum(axis=0) * dt
        sw = d.sweeps
        # Orders inside a stretch only: the regime there is known.
        pos = np.searchsorted(t, sw.t_ms, side="left")
        ok = (pos < len(t)) & (sw.t_ms >= t[0] - DT_MS)
        ok &= np.abs(t[np.minimum(pos, len(t) - 1)] - sw.t_ms) <= DT_MS
        reach.append(sw.reach_usdt[ok])
        probs.append(g[pos[ok]])
    r = np.concatenate(reach) if reach else np.zeros(0)
    pr = np.concatenate(probs) if probs else np.zeros((0, p.n_states))
    if len(r) == 0:
        raise ValueError("no taker orders inside the recorded stretches: cannot fit k and A")
    return F.fit_by_regime(r, pr, exposure, tick)


def crash_test(days: list[DayObs], p: R.JumpHMMParams, threshold: float, lead_s: float = 60.0) -> dict:
    """On each marked high-volatility window, does the causal filter flag the most violent state?

    Detected: pi(K-1) exceeds `threshold` at some grid time in [start - lead_s, end].
    Reported per window: the first such time relative to the window start, the share of
    the window spent above the threshold, the peak probability; and the share of time
    above it outside every window (false-alarm rate).
    """
    rows, outside_above, outside_n = [], 0, 0
    last = p.n_states - 1
    for d in days:
        t, g = _posteriors(d, p, smoothed=False)
        if len(t) == 0:
            continue
        hot = g[:, last] > threshold
        inside_any = np.zeros(len(t), bool)
        for w in d.windows:
            a, b = int(w["start_ms"]) - int(lead_s * 1000), int(w["end_ms"])
            sel = (t >= a) & (t <= b)
            inside_any |= (t >= w["start_ms"]) & (t <= b)
            if not sel.any():
                rows.append({"date": d.date, **w, "covered": False})
                continue
            first = np.flatnonzero(hot & sel)
            in_win = (t >= w["start_ms"]) & (t <= b)
            rows.append(
                {
                    "date": d.date,
                    **w,
                    "covered": True,
                    "detected": bool(first.size),
                    "lead_s": float((t[first[0]] - w["start_ms"]) / 1000.0) if first.size else None,
                    "share_above": float(hot[in_win].mean()) if in_win.any() else 0.0,
                    "peak_pi": float(g[sel, last].max()),
                }
            )
        outside_above += int(hot[~inside_any].sum())
        outside_n += int((~inside_any).sum())
    covered = [r for r in rows if r.get("covered")]
    det = [r for r in covered if r["detected"]]
    return {
        "threshold": threshold,
        "state": last,
        "windows": rows,
        "n_windows": len(covered),
        "n_detected": len(det),
        "detected_share": len(det) / len(covered) if covered else None,
        "median_lead_s": float(np.median([r["lead_s"] for r in det])) if det else None,
        "false_alarm_share": outside_above / outside_n if outside_n else 0.0,
    }


def _health_reference(train: list[np.ndarray], p: R.JumpHMMParams) -> dict[str, Any] | None:
    """The model-health monitors' training reference (adaptive/model_health.py), or None without the engine."""
    from ares.adaptive.model_health import HealthConfig, health_reference
    from ares.core.config import load_config
    from ares.core.engine import Library, find_library

    if find_library() is None:
        return None
    try:
        return health_reference(train, p, Library(), HealthConfig.from_config(load_config()))
    except ValueError:
        return None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _policy(path: Path | None, params_dir: Path) -> tuple[dict[str, Any], str]:
    """Quoting and risk numbers to carry over: the given file, else the newest released file, else the example."""
    if path is None:
        released = sorted(params_dir.glob("????-??-??_v*.json"))
        path = released[-1] if released else PARAMS_DIR / "example.json"
    return load_params(path), str(path)


def build_params(
    p: R.JumpHMMParams, fills: list[F.IntensityFit], policy: dict[str, Any], symbol: str, train_dates: list[str]
) -> dict[str, Any]:
    k = p.n_states
    return {
        "schema": 2,
        "version": "pending",
        "symbol": symbol,
        "fitted_on": {"from": train_dates[0], "to": train_dates[-1]},
        "hmm": {
            "dt_s": p.dt,
            "A": p.A.tolist(),
            "mu": p.mu.tolist(),
            "sigma": p.sigma.tolist(),
            "lam": p.lam.tolist(),
            "muJ": p.mu_j.tolist(),
            "sigJ": p.sigma_j.tolist(),
            "pi0": (p.stationary() / p.stationary().sum()).tolist(),
            "jump_model": p.jump_model,
            "labels": LABELS[k],
        },
        "fills": {"k": [f.k for f in fills], "A": [f.A for f in fills]},
        "quoting": dict(policy["quoting"]),
        "risk": dict(policy["risk"]),
        "validation": {"report": "pending", "dsr": 0.0, "pbo": 1.0},
    }


def _fix_rows(p: dict[str, Any]) -> None:
    """Rows of A and pi0 that sum to 1 to the last ulp after the float -> JSON round trip."""
    h = p["hmm"]
    for row in [*h["A"], h["pi0"]]:
        s = math.fsum(row)
        i = int(np.argmax(row))
        row[i] += 1.0 - s


def run_fit(s: FitSettings) -> FitOutcome:
    t_start = time.time()
    params_dir = Path(s.params_dir) if s.params_dir is not None else PARAMS_DIR
    report_dir = Path(s.report_dir) if s.report_dir is not None else DATA_DIR / "reports" / "params"
    paths = day_paths(s.date_from, s.date_to, s.symbol, s.clean_dir)
    if not paths:
        raise FileNotFoundError(
            f"no daily files for {s.symbol} from {s.date_from} to {s.date_to}; run `python -m ares convert` first"
        )
    _log(s, f"loading {len(paths)} day(s): {paths[0].stem} .. {paths[-1].stem}")
    days = [load_day_obs(p) for p in paths]
    days = [d for d in days if d.n_obs > 0]
    if not days:
        raise ValueError("no usable 100 ms returns in the window")
    dt = DT_MS / 1000.0
    train, test, train_dates, test_dates = split_days(days, s.holdout_days)
    n_train, n_test = sum(map(len, train)), sum(map(len, test))
    _log(s, f"train {len(train_dates)} day(s), {n_train} intervals; held out {len(test_dates)} day(s), {n_test}")

    tr_sample = sample_blocks(train, s.sample_hours, s.block_minutes, dt)
    te_sample = sample_blocks(test, s.sample_hours, s.block_minutes, dt)
    floor = R.default_sigma_floor(np.concatenate(train), dt)
    fit_kw: dict[str, Any] = {"dt": dt, "max_iter": s.max_iter, "sigma_floor": floor}

    _log(s, f"choosing K among {s.candidates} on {sum(map(len, tr_sample))} sampled intervals")
    sel = R.select_n_states_sequences(tr_sample, te_sample, candidates=s.candidates, **fit_kw)
    K = sel["selected"]
    table = [{k: v for k, v in row.items() if k != "fit"} for row in sel["table"]]
    for row in table:
        _log(s, f"  K={row['n_states']}: out-of-sample {row['oos_loglik_per_obs']:.5f} nats/interval")
    _log(s, f"selected K = {K}; {s.n_starts} starts for identifiability")

    ms = R.fit_multistart_sequences(
        tr_sample, n_starts=s.n_starts, n_states=K, rng=np.random.default_rng(s.seed), **fit_kw
    )
    _log(s, f"  {ms.n_agreeing}/{s.n_starts} starts agree; sigma spread {ms.sigma_spread:.2%}")

    _log(s, "final fit on every training stretch")
    final = R.fit_sequences(train, init=ms.best.params, dt=dt, max_iter=s.final_max_iter, sigma_floor=floor, warn=False)
    p = final.params
    oos = R.sequences_loglik(test, p) / n_test
    ins = final.loglik / n_train

    _log(s, "fill curves per regime")
    train_days = [d for d in days if d.date in set(train_dates)]
    fills = fit_fills(train_days, p, s.tick)
    for i, f in enumerate(fills):
        _log(s, f"  state {i}: k {f.k:.4g} /USDT, A {f.A:.4g} /s, R2 {f.r2:.3f} ({f.n_orders:.0f} orders)")

    policy, policy_src = _policy(s.policy_from, params_dir)
    threshold = float(policy["quoting"]["pull_liquidation"])
    crash = crash_test(days, p, threshold)
    _log(s, f"crash test: {crash['n_detected']}/{crash['n_windows']} high-volatility windows flagged")

    sigma_ok = bool(np.all(np.diff(p.sigma) > 0))
    gates = {
        "em_monotone": bool(final.monotone and ms.best.monotone),
        "em_converged": bool(final.converged),
        "identifiable_multistart": bool(ms.n_agreeing >= max(2, int(0.5 * s.n_starts)) and ms.sigma_spread < 0.05),
        "states_separated": sigma_ok,
        "out_of_sample_finite": bool(np.isfinite(oos)),
        "selected_beats_smaller": bool(
            min(s.candidates) == K
            or next(r for r in table if r["n_states"] == K)["oos_loglik_per_obs"]
            > max(r["oos_loglik_per_obs"] for r in table if r["n_states"] < K)
        ),
        "fill_curves_fitted": all(f.k > F.K_FLOOR and f.A > 0 for f in fills),
        "crash_test": bool(crash["n_windows"] == 0 or (crash["detected_share"] or 0.0) >= s.min_detect_share),
    }
    passed = all(gates.values())

    doc = build_params(p, fills, policy, s.symbol, train_dates)
    _fix_rows(doc)
    release = s.release_date or datetime.now(UTC).date().isoformat()
    version = next_version_path(release, params_dir).stem
    report_md = report_dir / f"{version}.md"
    report_json = report_dir / f"{version}.json"
    doc["validation"]["report"] = (
        report_md.relative_to(REPO_ROOT).as_posix() if report_md.is_relative_to(REPO_ROOT) else str(report_md)
    )
    diag = R.diagnostics(np.concatenate(train[: max(1, len(train))])[:400_000], final, uncertainty=False)
    doc["fit"] = {
        "tool": "python -m ares fit",
        "commit": _git_commit(),
        "window": {"from": s.date_from, "to": s.date_to},
        "train_days": train_dates,
        "holdout_days": test_dates,
        "n_train_intervals": n_train,
        "n_holdout_intervals": n_test,
        "selection": table,
        "selected_n_states": K,
        "multistart": {
            "n_starts": s.n_starts,
            "n_agreeing": ms.n_agreeing,
            "sigma_spread": ms.sigma_spread,
            "lam_spread": ms.lam_spread,
            "logliks": ms.logliks,
        },
        "loglik_per_interval": {"train": ins, "holdout": oos},
        "converged": final.converged,
        "iterations": final.n_iter,
        "sigma_floor_bps_per_sqrt_s": floor,
        "fills": [f.as_dict() for f in fills],
        "crash_test": {k: v for k, v in crash.items() if k != "windows"},
        "gates": gates,
        "historical_validation_passed": passed,
        "policy_from": policy_src,
        "validation_pending": "dsr/pbo come from the backtest gates (README section 17); live refuses this file until then",
    }
    ref = _health_reference(train, p)
    if ref is not None:
        doc["fit"]["health_reference"] = ref
        _log(s, f"health reference: {ref['n']} training intervals (model-health thresholds for the live loop)")
    path = write_params(doc, release, params_dir)
    if path.stem != version:  # another writer took that version meanwhile; the report follows the file
        version = path.stem
        report_md, report_json = report_dir / f"{version}.md", report_dir / f"{version}.json"
    doc = load_params(path)

    report = {
        "version": version,
        "params_file": str(path),
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(s).items()},
        "n_states": K,
        "selection": table,
        "multistart": doc["fit"]["multistart"],
        "params": doc["hmm"],
        "fills": [f.as_dict() | {"deltas": f.deltas[:40], "rates": f.rates[:40]} for f in fills],
        "loglik_per_interval": {"train": ins, "holdout": oos},
        "diagnostics": {k: v for k, v in diag.items() if k not in ("log_se",)},
        "crash_test": crash,
        "gates": gates,
        "passed": passed,
        "elapsed_s": time.time() - t_start,
        "mean_entropy_holdout": float(
            np.mean(
                normalized_entropy(np.concatenate([R.forward_filter(x, p.copy(pi0=p.stationary()))[0] for x in test]))
            )
        ),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, indent=2, default=_jsonable), encoding="utf-8")
    report_md.write_text(render_report(report), encoding="utf-8")
    _log(s, f"wrote {path}\n      {report_md}")
    _log(
        s,
        f"historical validation: {'PASSED' if passed else 'FAILED'} " + ", ".join(k for k, v in gates.items() if not v),
    )
    return FitOutcome(path, report_md, report_json, doc, report, passed, gates)


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


def render_report(r: dict[str, Any]) -> str:
    K = r["n_states"]
    h = r["params"]
    lines = [
        f"# Regime report — {r['version']}",
        "",
        f"Parameter file: `{r['params_file']}`  ",
        f"Historical validation: **{'PASSED' if r['passed'] else 'FAILED'}**",
        "",
        "## Gates",
        "",
        "| Gate | Result |",
        "| --- | --- |",
        *[f"| {k} | {'pass' if v else '**fail**'} |" for k, v in r["gates"].items()],
        "",
        "## Number of states (out-of-sample likelihood on held-out days)",
        "",
        "| K | Train nats/interval | Held-out nats/interval | BIC | Converged |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| {row['n_states']}{' ✓' if row['n_states'] == K else ''} | {row['train_loglik_per_obs']:.5f} | "
            f"{row['oos_loglik_per_obs']:.5f} | {row['bic']:.0f} | {row['converged']} |"
            for row in r["selection"]
        ],
        "",
        f"Identifiability: {r['multistart']['n_agreeing']}/{r['multistart']['n_starts']} starts reach the best "
        f"likelihood; their volatilities differ by at most {r['multistart']['sigma_spread']:.2%}.",
        "",
        "## Regimes",
        "",
        "| State | Label | σ bps/√s | μ bps/s | λ /s | μJ bps | σJ bps | Stay prob. | Mean dwell s | Share | k /USDT | A /s | Fill R² |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    d = r["diagnostics"]
    for i in range(K):
        f = r["fills"][i]
        lines.append(
            f"| {i} | {h['labels'][i]} | {h['sigma'][i]:.4g} | {h['mu'][i]:.3g} | {h['lam'][i]:.3g} | {h['muJ'][i]:.3g} | "
            f"{h['sigJ'][i]:.3g} | {h['A'][i][i]:.5f} | {d['mean_dwell_s'][i]:.3g} | {d['occupancy_share'][i]:.3f} | "
            f"{f['k']:.4g} | {f['A']:.4g} | {_fmt(f['r2'], 3)} |"
        )
    c = r["crash_test"]
    lines += [
        "",
        f"Log-likelihood per interval: train {r['loglik_per_interval']['train']:.5f}, held out "
        f"{r['loglik_per_interval']['holdout']:.5f}. Mean regime entropy on held-out days: {r['mean_entropy_holdout']:.3f}.",
        "",
        "## Crash test (marked high-volatility windows)",
        "",
        f"π(state {c['state']}) above {c['threshold']} within a window (or {60} s before it): "
        f"{c['n_detected']}/{c['n_windows']} windows; median lead {_fmt(c['median_lead_s'])} s; "
        f"share of time above the threshold outside every window {c['false_alarm_share']:.4f}.",
        "",
        "| Date | Start (UTC) | Minutes | Peak RV ratio | Move bps | Detected | Lead s | Share above | Peak π |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for w in c["windows"]:
        start = datetime.fromtimestamp(w["start_ms"] / 1000, UTC).strftime("%H:%M")
        mins = (w["end_ms"] - w["start_ms"]) / 60000
        lines.append(
            f"| {w['date']} | {start} | {mins:.0f} | {w['peak_ratio']:.1f} | {w['net_move_bps']:.0f} | "
            f"{w.get('detected', '-')} | {_fmt(w.get('lead_s'))} | {_fmt(w.get('share_above'), 3)} | {_fmt(w.get('peak_pi'), 3)} |"
        )
    lines += ["", f"Elapsed: {r['elapsed_s']:.0f} s.", ""]
    return "\n".join(lines)
