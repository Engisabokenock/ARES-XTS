"""Deflated Sharpe ratio (Bailey and López de Prado, 2014).

    DSR = Phi( (SR - SR0) sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1) / 4 SR^2) )
    SR0 = sqrt(V[SR_n]) ( (1 - gE) Phi^-1(1 - 1/N) + gE Phi^-1(1 - 1/(N e)) )

Sharpe ratios are per observation (not annualised); g4 is the raw kurtosis
(3 for a normal distribution). N is the number of configurations ever tried,
which is why every trial is logged (see registry.py).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(var_sr: float, n_trials: int) -> float:
    """SR0: the best Sharpe ratio expected from n_trials of pure noise."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def probabilistic_sharpe(sr: float, sr0: float, n_obs: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """P(true SR > sr0) given an observed per-period sr over n_obs returns."""
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n_obs - 1) / np.sqrt(denom)))


def deflated_sharpe(returns: np.ndarray, trial_sharpes: np.ndarray) -> float:
    """DSR of the selected strategy's returns, deflated by the Sharpe ratios of all N trials."""
    r = np.asarray(returns, dtype=float)
    sr = r.mean() / r.std(ddof=1)
    trial_sharpes = np.asarray(trial_sharpes, dtype=float)
    sr0 = expected_max_sharpe(
        float(np.var(trial_sharpes, ddof=1)) if len(trial_sharpes) > 1 else 0.0, len(trial_sharpes)
    )
    return probabilistic_sharpe(sr, sr0, len(r), float(stats.skew(r)), float(stats.kurtosis(r, fisher=False)))
