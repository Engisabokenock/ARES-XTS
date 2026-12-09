"""The objective every tuned parameter is chosen by (README section 16).

    J(theta) = E[PnL] - lambda1 CVaR_alpha(loss) - lambda2 E[q^2] - lambda3 TC

on per-period (one-minute) PnL, with loss = -PnL, q the inventory and TC the
transaction cost (fees paid). lambda1..3 are fixed before tuning starts.

CVaR is computed as Rockafellar and Uryasev's minimisation

    CVaR_alpha(L) = min_t  t + E[(L - t)^+] / (1 - alpha)

whose minimiser is VaR_alpha. For an empirical distribution the minimum is
attained at a sample point, so it is evaluated exactly over the sorted losses;
`cvar_tail` (the mean of the worst (1 - alpha) share, the atom at the quantile
split) is the same number by another route and the tests hold the two equal.

Robust scoring over scenarios (README section 16): the worst scenario's J, or a
low quantile of the scenario J's. And the hard rules, which are constraints, not
penalties: the daily loss limit, P(daily loss breach) and the house rule of this
project, no losing day on unseen data (`no_loss`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _arr(x: npt.ArrayLike) -> FloatArray:
    return np.asarray(x, dtype=np.float64).ravel()


def cvar_ru(losses: npt.ArrayLike, alpha: float = 0.99) -> float:
    """CVaR_alpha by the Rockafellar-Uryasev minimisation over t (exact for an empirical distribution)."""
    loss = np.sort(_arr(losses))
    n = len(loss)
    if n == 0:
        raise ValueError("no losses")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    # F(t) = t + mean((L - t)^+) / (1 - alpha) is convex and piecewise linear with kinks at the
    # sample points, so its minimum is at one of them.
    tail = np.concatenate([np.cumsum(loss[::-1])[::-1], [0.0]])  # tail[i] = sum(loss[i:])
    idx = np.arange(n)
    excess = tail[idx + 1] - loss * (n - 1 - idx)  # sum over j > i of (loss_j - loss_i), losses sorted
    f = loss + excess / (n * (1.0 - alpha))
    return float(f.min())


def var(losses: npt.ArrayLike, alpha: float = 0.99) -> float:
    """VaR_alpha: the smallest loss l with P(L <= l) >= alpha (the lower alpha-quantile)."""
    loss = np.sort(_arr(losses))
    k = int(math.ceil(alpha * len(loss))) - 1
    return float(loss[min(max(k, 0), len(loss) - 1)])


def cvar_tail(losses: npt.ArrayLike, alpha: float = 0.99) -> float:
    """CVaR_alpha as the expected loss in the worst (1 - alpha) tail, splitting the atom at VaR."""
    loss = np.sort(_arr(losses))[::-1]
    n = len(loss)
    m = (1.0 - alpha) * n  # tail mass, in observations
    whole = int(math.floor(m + 1e-12))
    frac = m - whole
    total = float(loss[:whole].sum()) + (frac * float(loss[whole]) if whole < n else 0.0)
    return total / m


@dataclass(frozen=True)
class ObjectiveWeights:
    """lambda1 (CVaR), lambda2 (inventory, per BTC^2), lambda3 (transaction cost); fixed before tuning."""

    cvar: float = 1.0
    inventory: float = 0.0
    cost: float = 0.0
    alpha: float = 0.99


@dataclass
class ObjectiveValue:
    value: float
    mean_pnl: float
    cvar_loss: float
    mean_q2: float
    cost: float

    def as_dict(self) -> dict[str, float]:
        return {
            "value": self.value,
            "mean_pnl": self.mean_pnl,
            "cvar_loss": self.cvar_loss,
            "mean_q2": self.mean_q2,
            "cost": self.cost,
        }


def objective(
    pnl: npt.ArrayLike,
    inventory: npt.ArrayLike | None = None,
    cost: float = 0.0,
    w: ObjectiveWeights | None = None,
) -> ObjectiveValue:
    """J = E[PnL] - l1 CVaR(-PnL) - l2 E[q^2] - l3 TC on per-period PnL."""
    w = ObjectiveWeights() if w is None else w
    r = _arr(pnl)
    if len(r) == 0:
        return ObjectiveValue(0.0, 0.0, 0.0, 0.0, cost)
    q = _arr(inventory) if inventory is not None else np.zeros(1)
    mean = float(r.mean())
    cv = cvar_ru(-r, w.alpha)
    q2 = float(np.mean(q * q)) if len(q) else 0.0
    value = mean - w.cvar * cv - w.inventory * q2 - w.cost * cost
    return ObjectiveValue(value, mean, cv, q2, cost)


def robust_score(values: npt.ArrayLike, mode: Literal["worst", "quantile"] = "worst", q: float = 0.10) -> float:
    """max over theta of min over scenarios: the worst scenario's J, or its q-quantile."""
    v = _arr(values)
    if len(v) == 0:
        raise ValueError("no scenarios")
    return float(v.min()) if mode == "worst" else float(np.quantile(v, q))


@dataclass
class ConstraintReport:
    ok: bool
    violations: list[str] = field(default_factory=list)


def no_loss(daily_pnl: npt.ArrayLike, tolerance: float = 0.0) -> ConstraintReport:
    """The house rule: no day may end below -tolerance USDT after fees."""
    d = _arr(daily_pnl)
    bad = [f"day {i}: {x:.6f} USDT" for i, x in enumerate(d) if x < -tolerance]
    return ConstraintReport(not bad, bad)


def loss_limit(daily_pnl: npt.ArrayLike, daily_loss_usdt: float) -> ConstraintReport:
    """Hard limit: no day loses more than the daily loss limit (the kill switch's level)."""
    d = _arr(daily_pnl)
    bad = [f"day {i}: {x:.6f} USDT beyond -{daily_loss_usdt}" for i, x in enumerate(d) if x < -daily_loss_usdt]
    return ConstraintReport(not bad, bad)


def breach_probability_upper(n_days: int, n_breaches: int, level: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound on P(daily loss breach) from n_breaches in n_days.

    README section 16 asks P(breach) < 1%; with zero breaches this bound is 1 - (1 - level)^(1/n),
    so about 300 clean days are needed before it drops under 1% at 95% confidence.
    """
    if n_days <= 0:
        return 1.0
    if n_breaches >= n_days:
        return 1.0
    from scipy import stats

    return float(stats.beta.ppf(level, n_breaches + 1, n_days - n_breaches))
