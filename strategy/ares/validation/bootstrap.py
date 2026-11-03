"""Block bootstrap confidence intervals that preserve autocorrelation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def sharpe(x: np.ndarray, periods_per_year: float = 1.0) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0


def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """One resample of n indices built from contiguous blocks that wrap around."""
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def block_bootstrap(
    x: np.ndarray,
    stat: Callable[[np.ndarray], float],
    block: int = 50,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Bootstrap distribution of stat(x). x may be 1-D or (T, k) for paired series."""
    rng = np.random.default_rng() if rng is None else rng
    x = np.asarray(x)
    n = len(x)
    return np.array([stat(x[circular_block_indices(n, block, rng)]) for _ in range(n_boot)])


def block_bootstrap_ci(
    x: np.ndarray,
    stat: Callable[[np.ndarray], float] = np.mean,
    block: int = 50,
    n_boot: int = 2000,
    level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """(estimate, lower, upper) percentile interval. A result counts only if it excludes zero."""
    dist = block_bootstrap(x, stat, block, n_boot, rng)
    a = (1.0 - level) / 2.0
    return float(stat(np.asarray(x))), float(np.quantile(dist, a)), float(np.quantile(dist, 1.0 - a))


def paired_improvement_lower_bound(
    candidate: np.ndarray,
    baseline: np.ndarray,
    block: int = 50,
    n_boot: int = 2000,
    level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> float:
    """One-sided lower confidence bound on mean(candidate - baseline) PnL, resampled in paired blocks.

    A research-ring model is admitted only if this is above zero.
    """
    diff = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    dist = block_bootstrap(diff, np.mean, block, n_boot, rng)
    return float(np.quantile(dist, 1.0 - level))


def paired_improvement_pvalue(
    candidate: np.ndarray,
    baseline: np.ndarray,
    block: int = 50,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
) -> float:
    """One-sided bootstrap p-value for H0: mean improvement <= 0 (centred resampling)."""
    diff = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    obs = diff.mean()
    dist = block_bootstrap(diff - obs, np.mean, block, n_boot, rng)
    return float((np.sum(dist >= obs) + 1) / (n_boot + 1))
