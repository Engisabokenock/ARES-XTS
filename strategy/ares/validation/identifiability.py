"""Identifiability (verification step 9): multi-start agreement and a well-conditioned Fisher information.

A fitted model is identifiable when

  * the starts that reach the best likelihood agree on the parameters
    (regime.fit_multistart_sequences: their volatilities within `max_spread`), and
  * the observed information I = -d^2 ln L / d theta^2 (log-parameters of one state,
    by central differences) is positive definite and well conditioned: its
    condition number lambda_max / lambda_min stays below `max_condition`.

A singular or near-singular I means some direction in parameter space leaves the
likelihood flat: the data cannot tell those parameter values apart. The standard
errors sqrt(diag(I^-1)) of the log-parameters are reported with it (0.1 = about
plus or minus 10 percent).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ares.models import regime as R

NAMES = ("sigma", "lam", "sigma_j")


def observed_information(
    xs: list[np.ndarray], p: R.JumpHMMParams, state: int, names: tuple[str, ...] = NAMES, h: float = 0.05
) -> np.ndarray:
    """-Hessian of the log-likelihood in the log-parameters `names` of one state (central differences)."""
    k = len(names)

    def ll(delta: np.ndarray) -> float:
        changes = {}
        for name, d in zip(names, delta, strict=True):
            arr = getattr(p, name).copy()
            arr[state] *= np.exp(d)
            changes[name] = arr
        return R.sequences_loglik(xs, p.copy(**changes), start=p.pi0)

    f0 = ll(np.zeros(k))
    H = np.zeros((k, k))
    e = np.eye(k) * h
    for a in range(k):
        H[a, a] = (ll(e[a]) - 2 * f0 + ll(-e[a])) / h**2
        for b in range(a + 1, k):
            H[a, b] = H[b, a] = (ll(e[a] + e[b]) - ll(e[a] - e[b]) - ll(-e[a] + e[b]) + ll(-e[a] - e[b])) / (4 * h**2)
    return -H


def condition_number(info: np.ndarray) -> float:
    """lambda_max / lambda_min of a symmetric matrix; inf when it is not positive definite."""
    w = np.linalg.eigvalsh(0.5 * (info + info.T))
    return float(w[-1] / w[0]) if w[0] > 0 else float("inf")


@dataclass
class IdentifiabilityReport:
    n_starts: int
    n_agreeing: int
    sigma_spread: float
    condition: list[float]
    log_se: list[dict[str, float]]
    identifiable: bool
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "n_starts": self.n_starts,
            "n_agreeing": self.n_agreeing,
            "sigma_spread": self.sigma_spread,
            "condition": self.condition,
            "log_se": self.log_se,
            "identifiable": self.identifiable,
            "reasons": self.reasons,
        }


def assess(
    xs: list[np.ndarray],
    ms: R.MultiStartResult,
    max_spread: float = 0.05,
    max_condition: float = 1e6,
    min_agree_share: float = 0.5,
    names: tuple[str, ...] = NAMES,
) -> IdentifiabilityReport:
    p = ms.best.params
    conds, ses, reasons = [], [], []
    for i in range(p.n_states):
        info = observed_information(xs, p, i, names)
        c = condition_number(info)
        conds.append(c)
        try:
            se = np.sqrt(np.maximum(np.diag(np.linalg.inv(info)), 0.0))
        except np.linalg.LinAlgError:
            se = np.full(len(names), np.inf)
        ses.append(dict(zip(names, se.tolist(), strict=True)))
        if not c < max_condition:
            reasons.append(f"state {i}: Fisher information condition number {c:.3g} >= {max_condition:g}")
    n = len(ms.logliks)
    if ms.n_agreeing < max(2, int(np.ceil(min_agree_share * n))):
        reasons.append(f"only {ms.n_agreeing}/{n} starts reach the best likelihood")
    if not ms.sigma_spread < max_spread:
        reasons.append(f"agreeing starts differ in sigma by {ms.sigma_spread:.2%}")
    return IdentifiabilityReport(n, ms.n_agreeing, ms.sigma_spread, conds, ses, not reasons, reasons)
