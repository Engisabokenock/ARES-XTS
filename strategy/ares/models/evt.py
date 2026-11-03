"""Tail risk: peaks over threshold, VaR and CVaR (README section 14).

Losses are volatility-standardised first (McNeil-Frey), then excesses over a
high threshold u follow a generalised Pareto distribution:

    P(X - u <= x | X > u) = 1 - (1 + xi x / beta)^(-1/xi)

    VaR_p  = u + (beta / xi) * [ ((n / N_u) (1 - p))^(-xi) - 1 ]
    CVaR_p = VaR_p / (1 - xi) + (beta - xi u) / (1 - xi)        (xi < 1)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

XI_ZERO = 1e-8


def fit_gpd(excesses: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood (xi, beta) for excesses over the threshold (location fixed at 0)."""
    excesses = np.asarray(excesses, dtype=float)
    if len(excesses) < 10:
        raise ValueError("need at least 10 exceedances to fit a GPD")
    xi, _, beta = stats.genpareto.fit(excesses, floc=0.0)
    return float(xi), float(beta)


def gpd_var(p: float, u: float, xi: float, beta: float, n: int, n_u: int) -> float:
    tail = (n / n_u) * (1.0 - p)
    if abs(xi) < XI_ZERO:
        return u - beta * np.log(tail)
    return u + beta / xi * (tail ** (-xi) - 1.0)


def gpd_cvar(p: float, u: float, xi: float, beta: float, n: int, n_u: int) -> float:
    if xi >= 1.0:
        raise ValueError("CVaR is infinite for xi >= 1")
    var = gpd_var(p, u, xi, beta, n, n_u)
    return var / (1.0 - xi) + (beta - xi * u) / (1.0 - xi)


@dataclass
class TailModel:
    """GPD tail of a loss series (positive numbers = losses)."""

    u: float
    xi: float
    beta: float
    n: int
    n_u: int

    @classmethod
    def fit(cls, losses: np.ndarray, threshold_quantile: float = 0.975) -> TailModel:
        losses = np.asarray(losses, dtype=float)
        u = float(np.quantile(losses, threshold_quantile))
        exc = losses[losses > u] - u
        xi, beta = fit_gpd(exc)
        return cls(u=u, xi=xi, beta=beta, n=len(losses), n_u=len(exc))

    def var(self, p: float) -> float:
        return gpd_var(p, self.u, self.xi, self.beta, self.n, self.n_u)

    def cvar(self, p: float) -> float:
        return gpd_cvar(p, self.u, self.xi, self.beta, self.n, self.n_u)


def standardize(returns: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """McNeil-Frey: divide by the current conditional volatility so calm and wild periods compare."""
    return np.asarray(returns, dtype=float) / np.asarray(sigma, dtype=float)


def ewma_sigma(returns: np.ndarray, halflife: float = 60.0, init: float | None = None) -> np.ndarray:
    """Causal EWMA volatility: sigma_t uses returns up to t - 1 only."""
    r = np.asarray(returns, dtype=float)
    a = 1.0 - 0.5 ** (1.0 / halflife)
    var = np.empty_like(r)
    v = float(np.var(r[: min(len(r), 100)])) if init is None else init**2
    for t in range(len(r)):
        var[t] = v
        v = (1.0 - a) * v + a * r[t] ** 2
    return np.sqrt(var)


def threshold_stability(losses: np.ndarray, quantiles=(0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99)) -> np.ndarray:
    """Fitted xi at each threshold quantile: choose u where the shape stops changing."""
    out = []
    for q in quantiles:
        u = np.quantile(losses, q)
        exc = losses[losses > u] - u
        out.append((q, *fit_gpd(exc)) if len(exc) >= 10 else (q, np.nan, np.nan))
    return np.asarray(out)


def kupiec_pof(n_exceed: int, n: int, p_tail: float) -> tuple[float, float]:
    """Kupiec proportion-of-failures test: H0 is an exceedance rate of p_tail (e.g. 0.01 for VaR99)."""
    x, pi_hat = n_exceed, n_exceed / n

    def ll(q: float) -> float:
        q = min(max(q, 1e-300), 1.0 - 1e-16)
        return (n - x) * np.log1p(-q) + x * np.log(q)

    lr = -2.0 * (ll(p_tail) - ll(pi_hat))
    return float(lr), float(stats.chi2.sf(lr, df=1))


def inventory_cap_from_cvar(cvar_return: float, price: float, daily_loss_limit: float, share: float = 0.2) -> float:
    """Largest inventory whose one-period CVaR stays under `share` of the daily loss limit.

    cvar_return is the CVaR of the one-minute return as a fraction of price (already
    multiplied back by the current volatility).
    """
    return share * daily_loss_limit / (cvar_return * price)
