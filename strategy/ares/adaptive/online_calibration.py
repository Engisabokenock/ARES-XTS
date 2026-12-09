"""Online calibration: the live fill-model check and re-fit proposals (README sections 10, 15).

    fill check   for each decision interval and side we quoted, the model's probability of
                 at least one fill, p = 1 - exp(-A_eff exp(-k_eff delta) dt) (delta: distance
                 of our quote from the mid, k_eff and A_eff blended by the regime vector),
                 against what happened, y in {0, 1}. Brier score (p - y)^2; its excess over
                 what a calibrated model would score, p (1 - p), feeds a CUSUM (fill_brier).
    estimates    per regime, weighted by the regime vector: sigma from the 100 ms returns;
                 k and A from our own quotes by the exposure method (fills per second of
                 quote time in distance buckets; ln rate = ln A - k delta by weighted least
                 squares).
    proposals    propose() writes a candidate parameter file to config/params/proposals/,
                 marked unvalidated (dsr 0, pbo 1): the live loop refuses it by
                 construction, and nothing here can activate it. A new file only goes live
                 after the backtest gates (python -m ares tune / validate) and a human.

Memory is bounded: per-regime sums over fixed distance buckets, nothing per event.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ares.adaptive.drift_detection import Cusum
from ares.core.params import dumps_params
from ares.core.paths import PARAMS_DIR

PROPOSALS_DIR = PARAMS_DIR / "proposals"


def fill_probability(delta_usdt: float, pi: npt.ArrayLike, k: npt.ArrayLike, A: npt.ArrayLike, dt_s: float) -> float:
    """P(at least one fill within dt) for a quote delta from the mid, regime-blended intensity."""
    w = np.asarray(pi, dtype=float)
    lam = float(np.sum(w * np.asarray(A, dtype=float) * np.exp(-np.asarray(k, dtype=float) * max(0.0, delta_usdt))))
    return 1.0 - math.exp(-lam * dt_s)


@dataclass
class FillCalibration:
    """Brier check of the fill model on our own quotes, and the exposure statistics for k and A."""

    k: list[float]
    A: list[float]
    tick_usdt: float
    nu: float = 0.02  # allowance on the Brier excess per observation
    h: float = 25.0
    min_obs: int = 2000  # no alarm before this many quote intervals
    n_buckets: int = 50
    n: int = 0
    cusum: Cusum = field(init=False)
    exposure: npt.NDArray[np.float64] = field(init=False)  # (K, buckets) quote-seconds
    fills: npt.NDArray[np.float64] = field(init=False)  # (K, buckets) fills
    brier: float = 0.0
    brier_ref: float = 0.0

    def __post_init__(self) -> None:
        K = len(self.k)
        self.cusum = Cusum(self.nu, self.h)
        self.exposure = np.zeros((K, self.n_buckets))
        self.fills = np.zeros((K, self.n_buckets))

    def observe(self, delta_usdt: float, pi: npt.ArrayLike, dt_s: float, filled: bool) -> bool:
        """One side's quote over one interval; returns whether the alarm is on."""
        p = fill_probability(delta_usdt, pi, self.k, self.A, dt_s)
        y = 1.0 if filled else 0.0
        self.n += 1
        self.brier += (p - y) ** 2
        self.brier_ref += p * (1.0 - p)
        b = min(self.n_buckets - 1, max(0, int(delta_usdt / self.tick_usdt)))
        w = np.asarray(pi, dtype=float)
        self.exposure[:, b] += w * dt_s
        self.fills[:, b] += w * y
        alarm = self.cusum.update((p - y) ** 2 - p * (1.0 - p))
        return alarm and self.n >= self.min_obs

    @property
    def alarm(self) -> bool:
        return self.cusum.alarm and self.n >= self.min_obs

    def estimate_k_A(self, min_exposure_s: float = 30.0) -> list[tuple[float, float] | None]:
        """(k, A) per regime from the exposure buckets, or None where there is too little data."""
        out: list[tuple[float, float] | None] = []
        delta = (np.arange(self.n_buckets) + 0.5) * self.tick_usdt
        for j in range(len(self.k)):
            e, f = self.exposure[j], self.fills[j]
            ok = (e >= min_exposure_s) & (f > 0)
            if ok.sum() < 3:
                out.append(None)
                continue
            y = np.log(f[ok] / e[ok])
            X = np.stack([np.ones(ok.sum()), -delta[ok]], axis=1)
            W = np.sqrt(f[ok])
            coef, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
            out.append((float(coef[1]), float(math.exp(coef[0]))))
        return out


@dataclass
class SigmaEstimator:
    """Per-regime diffusive volatility (bps per sqrt(s)) from 100 ms returns weighted by pi."""

    n_states: int
    dt_s: float
    w: npt.NDArray[np.float64] = field(init=False)
    s2: npt.NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        self.w = np.zeros(self.n_states)
        self.s2 = np.zeros(self.n_states)

    def observe(self, x_bps: float, pi: npt.ArrayLike) -> None:
        p = np.asarray(pi, dtype=float)
        self.w += p
        self.s2 += p * x_bps * x_bps

    def sigma(self, min_weight: float = 1000.0) -> list[float | None]:
        return [
            math.sqrt(self.s2[j] / self.w[j] / self.dt_s) if self.w[j] >= min_weight else None
            for j in range(self.n_states)
        ]


def propose(
    current: dict[str, Any],
    sigma: list[float | None],
    k_A: list[tuple[float, float] | None],
    reason: str,
    directory: str | Path | None = None,
    now: datetime | None = None,
) -> Path:
    """Write a candidate parameter file; never activates it.

    Only fitted numbers with enough data change. The file is marked unvalidated
    (dsr 0, pbo 1), so live_refusal() rejects it until the backtest gates have run.
    """
    doc = copy.deepcopy(current)
    for j, s in enumerate(sigma):
        if s is not None:
            doc["hmm"]["sigma"][j] = s
    # The schema wants sigma ascending (state K-1 is the liquidation regime): keep the old order if a
    # noisy estimate would break it.
    if any(b <= a for a, b in zip(doc["hmm"]["sigma"], doc["hmm"]["sigma"][1:], strict=False)):
        doc["hmm"]["sigma"] = list(current["hmm"]["sigma"])
    for j, ka in enumerate(k_A):
        if ka is not None and ka[0] > 0 and ka[1] > 0:
            doc["fills"]["k"][j], doc["fills"]["A"][j] = ka
    t = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    doc["version"] = f"{current['version']}-proposal-{t}"
    doc["validation"] = {"report": "pending: python -m ares tune / validate", "dsr": 0.0, "pbo": 1.0}
    fit = dict(doc.get("fit", {}))
    fit.pop("health_reference", None)  # the training reference belongs to the file it was fitted with
    fit["proposed_by"] = {"tool": "adaptive/online_calibration.propose", "reason": reason, "base": current["version"]}
    doc["fit"] = fit
    out_dir = Path(directory) if directory is not None else PROPOSALS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    base_version = doc["version"]
    for n in range(1, 1000):  # two proposals in one second get distinct names; nothing is overwritten
        if n > 1:
            doc["version"] = f"{base_version}-{n}"
        path = out_dir / f"{doc['version']}.json"
        try:
            with open(path, "x", encoding="utf-8", newline="\n") as f:
                f.write(dumps_params(doc))
            return path
        except FileExistsError:
            continue
    raise FileExistsError(f"too many proposals named {base_version}")


def load_proposal(path: str | Path) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return out
