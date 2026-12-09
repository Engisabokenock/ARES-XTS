"""Model health: the monitors and the health ladder (README section 15).

    monitor      statistic                                         alarm
    HMM          CUSUM on the prequential log-loss excess          S_t > h       (hmm_cusum)
                 e_t = min(l_t - lbar_t, clip), l_t = -log p(x_t | past), lbar_t =
                 sum_j pred_t(j) lbar_j the loss the model itself expects given its
                 regime forecast (a volatile spell is not a model failure); the clip
                 (5 sd) keeps one jump, which the model expects now and then, from
                 crossing h on its own: only a sustained excess does
    HMM          calibration: W1 between the rolling PIT values    over threshold (hmm_pit)
                 and the PIT values on training data, persist times running
    market       W1 between rolling returns and training returns  over threshold (market_w1)
                 persist times running
    fill model   Brier excess of our own quotes (live only;        CUSUM over h  (fill_brier)
                 adaptive/online_calibration.py)

    ladder       green  no alarm
                 amber  one alarm: spread x1.5, size halved (the engine applies it), re-fit queued
                 red    an HMM alarm, or two alarms: quotes pulled and inventory unwound (the
                        engine does both), re-fit
                 stop   two reds in one UTC day: killed until a human resumes

Calibration is judged against training, not against perfection: a real market is
never exactly a three-state HMM, and a KS test of PIT uniformity over thousands of
points would alarm all day. What matters is that the model is no worse calibrated,
and the market no further from what it was fitted on, than in training. Thresholds
are the `w1_quantile` of W1 over windows of the reference itself.

The reference comes from the parameter file's fit.health_reference
(health_reference(), written by `python -m ares fit`) or, without one, from the
file's own HMM simulated with a fixed seed: either way the backtest and the live
loop use the same numbers. The ladder only ever proposes a re-fit
(online_calibration.propose); nothing here activates parameters.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import numpy.typing as npt

from ares.adaptive.drift_detection import QUANTILE_LEVELS, Cusum, ShiftMonitor, quantile_sketch, w1_threshold
from ares.core import engine as E
from ares.models import regime as R

GREEN, AMBER, RED, STOP = E.HEALTH_GREEN, E.HEALTH_AMBER, E.HEALTH_RED, E.HEALTH_STOP
LEVEL_NAMES = E.HEALTH_NAMES
HMM_ALARMS = frozenset({"hmm_cusum", "hmm_pit"})
DAY_MS = 86_400_000


@dataclass(frozen=True)
class HealthConfig:
    cusum_k_sd: float = 0.5  # allowance nu, in standard deviations of the log-loss residual
    cusum_h_sd: float = 40.0  # threshold h, in standard deviations
    cusum_clip_sd: float = 5.0  # largest single step, in standard deviations
    pit_window: int = 6000  # 10 minutes of 100 ms steps
    pit_every: int = 600
    w1_window: int = 6000
    w1_every: int = 600
    w1_quantile: float = 0.999
    w1_persist: int = 3  # consecutive checks over the threshold before an alarm
    threshold_draws: int = 1000
    reference_steps: int = 400000
    reference_seed: int = 20260101

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> HealthConfig:
        h = config.get("health", {})
        names = cls.__dataclass_fields__
        return cls(**{k: h[k] for k in names if k in h})


def make_filter(params: R.JumpHMMParams, library: E.Library) -> E.RegimeFilter:
    logw = R.jump_log_weights(params)
    mean, var = R.component_moments(params, logw.shape[1] - 1)
    return E.RegimeFilter(library, params.A, mean, logw, var)


def price_path(x_bps: npt.ArrayLike, m0: float = 100.0) -> npt.NDArray[np.float64]:
    """Microprices whose consecutive log-returns are x (bps): m[0] = m0, len(x) + 1 points."""
    x = np.asarray(x_bps, dtype=float)
    return m0 * np.exp(np.concatenate([[0.0], np.cumsum(x)]) * 1e-4)


@dataclass
class ReferenceSeries:
    loss: npt.NDArray[np.float64]  # l_t = -log p(x_t | past)
    pred: npt.NDArray[np.float64]  # (n, K) regime forecast before each step
    pit: npt.NDArray[np.float64]
    returns: npt.NDArray[np.float64]


def reference_series(xs: Sequence[npt.ArrayLike], params: R.JumpHMMParams, library: E.Library) -> ReferenceSeries:
    """Run the live filter over reference return sequences (each from the stationary law)."""
    f = make_filter(params, library)
    stat = params.stationary()
    A = np.asarray(params.A, dtype=float)
    loss, pred, pit, ret = [], [], [], []
    for x in xs:
        arr = np.asarray(x, dtype=float)
        if len(arr) < 2:
            continue
        f.reset(stat)
        post, st = f.run(price_path(arr))
        loss.append(-st[:, 1])
        pred.append(np.vstack([stat[None, :], post[:-1] @ A]))
        pit.append(st[:, 2])
        ret.append(st[:, 0])
    if not loss:
        raise ValueError("no reference sequence long enough")
    return ReferenceSeries(np.concatenate(loss), np.concatenate(pred), np.concatenate(pit), np.concatenate(ret))


def reference_from_series(r: ReferenceSeries, cfg: HealthConfig) -> dict[str, Any]:
    """Everything the monitors need, as fit.health_reference carries it."""
    lbar, *_ = np.linalg.lstsq(r.pred, r.loss, rcond=None)
    resid = r.loss - r.pred @ lbar
    out: dict[str, Any] = {
        "logloss_by_state": [float(v) for v in lbar],
        "logloss_sd": float(np.std(resid)),
        "returns_q": [float(v) for v in quantile_sketch(r.returns)],
        "pit_q": [float(v) for v in quantile_sketch(r.pit)],
        "n": int(len(r.loss)),
        "window": int(cfg.w1_window),
        "quantile": float(cfg.w1_quantile),
    }
    if len(r.returns) >= 2 * max(cfg.w1_window, cfg.pit_window):
        out["w1_threshold"] = w1_threshold(r.returns, cfg.w1_window, cfg.w1_quantile, cfg.threshold_draws)
        out["pit_threshold"] = w1_threshold(r.pit, cfg.pit_window, cfg.w1_quantile, cfg.threshold_draws)
    return out


def health_reference(
    xs: Sequence[npt.ArrayLike], params: R.JumpHMMParams, library: E.Library, cfg: HealthConfig | None = None
) -> dict[str, Any]:
    """fit.health_reference for a parameter file, from the training return sequences."""
    return reference_from_series(reference_series(xs, params, library), cfg or HealthConfig())


@lru_cache(maxsize=16)
def _simulated_reference(hmm_json: str, cfg_json: str, library_path: str) -> str:
    params = R.JumpHMMParams.from_dict(json.loads(hmm_json))
    cfg = HealthConfig(**json.loads(cfg_json))
    x, _ = R.simulate(params, cfg.reference_steps, np.random.default_rng(cfg.reference_seed))
    lib = E.Library(library_path)
    return json.dumps(reference_from_series(reference_series([x], params, lib), cfg))


def simulated_reference(params: R.JumpHMMParams, library: E.Library, cfg: HealthConfig) -> dict[str, Any]:
    """The reference simulated from the HMM itself (fixed seed; cached per model and settings)."""
    out: dict[str, Any] = json.loads(
        _simulated_reference(json.dumps(params.to_dict(), sort_keys=True), json.dumps(asdict(cfg)), str(library.path))
    )
    return out


class HealthLadder:
    """green -> amber -> red -> stop, from the set of active alarms (README section 15)."""

    def __init__(self) -> None:
        self.level = GREEN
        self.alarms: dict[str, bool] = {}
        self.reds_by_day: dict[int, int] = {}
        self.stopped = False
        self.refit_queued = False
        self.transitions: list[tuple[int, int, int, tuple[str, ...]]] = []  # (t_ms, from, to, active alarms)

    def active(self) -> tuple[str, ...]:
        return tuple(sorted(k for k, v in self.alarms.items() if v))

    def update(self, t_ms: int, alarms: Mapping[str, bool]) -> int:
        self.alarms.update(alarms)
        active = self.active()
        if self.stopped:
            lvl = STOP
        elif any(a in HMM_ALARMS for a in active) or len(active) >= 2:
            lvl = RED
        elif len(active) == 1:
            lvl = AMBER
        else:
            lvl = GREEN
        if lvl == RED and self.level < RED:
            day = t_ms // DAY_MS
            self.reds_by_day[day] = self.reds_by_day.get(day, 0) + 1
            if self.reds_by_day[day] >= 2:
                self.stopped = True
                lvl = STOP
        if lvl >= AMBER and self.level < AMBER:
            self.refit_queued = True
        if lvl != self.level:
            self.transitions.append((t_ms, self.level, lvl, active))
            if len(self.transitions) > 1000:  # bounded: a long run keeps only the recent history
                del self.transitions[:500]
            self.level = lvl
        for d in [d for d in self.reds_by_day if d < t_ms // DAY_MS - 1]:  # bounded too
            del self.reds_by_day[d]
        return lvl

    def reds_today(self, t_ms: int) -> int:
        return self.reds_by_day.get(t_ms // DAY_MS, 0)

    def resume(self, t_ms: int) -> None:
        """A human resumed after a stop: the day's red count starts again."""
        self.stopped = False
        self.reds_by_day[t_ms // DAY_MS] = 0
        self.update(t_ms, {})


@dataclass
class MarketHealth:
    """The market-data monitors, stepped once per regime-filter step."""

    params: R.JumpHMMParams
    library: E.Library
    config: HealthConfig = field(default_factory=HealthConfig)
    reference: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        c = self.config
        K = self.params.n_states
        ref = dict(self.reference or {})
        need = {"logloss_by_state", "logloss_sd", "returns_q", "pit_q", "w1_threshold", "pit_threshold"}
        usable = (
            need <= set(ref)
            and len(ref["logloss_by_state"]) == K
            and int(ref.get("window", -1)) == c.w1_window == c.pit_window
            and float(ref.get("quantile", -1.0)) == c.w1_quantile
        )
        if not usable:
            ref = simulated_reference(self.params, self.library, c)
        self.reference_source = "parameter file" if usable else "simulated from the HMM"
        sd = max(float(ref["logloss_sd"]), 1e-9)
        self.expected_loss = np.asarray(ref["logloss_by_state"], dtype=float)
        self.cusum = Cusum(c.cusum_k_sd * sd, c.cusum_h_sd * sd)
        self.clip = c.cusum_clip_sd * sd
        for key in ("returns_q", "pit_q"):
            if len(ref[key]) != len(QUANTILE_LEVELS):
                raise ValueError(f"health reference {key} has the wrong number of quantiles")
        self.pit = ShiftMonitor(ref["pit_q"], c.pit_window, c.pit_every, float(ref["pit_threshold"]), c.w1_persist)
        self.shift = ShiftMonitor(ref["returns_q"], c.w1_window, c.w1_every, float(ref["w1_threshold"]), c.w1_persist)
        self.n_steps = 0

    def on_step(self, x_bps: float, logpred: float, pit: float, expected_loss: float) -> dict[str, bool]:
        """One filter step's statistics (RegimeFilter.step: x, log p(x | past), PIT, expected loss)."""
        self.n_steps += 1
        return {
            "hmm_cusum": self.cusum.update(min(-logpred - expected_loss, self.clip)),
            "hmm_pit": self.pit.update(pit),
            "market_w1": self.shift.update(x_bps),
        }

    def summary(self) -> dict[str, float]:
        return {
            "cusum_s": self.cusum.s,
            "cusum_h": self.cusum.h,
            "pit_w1": self.pit.distance,
            "pit_threshold": self.pit.threshold,
            "returns_w1": self.shift.distance,
            "returns_threshold": self.shift.threshold,
            "steps": float(self.n_steps),
        }
