"""Drift and calibration detectors for the model-health monitor (README section 15).

    CUSUM        S_t = max(0, S_{t-1} + e_t - nu); alarm when S_t > h, released when it
                 falls back below release * h (so one excursion is one alarm, not a flicker)
    PIT          the probability integral transform u_t = F(x_t | past) is uniform when the
                 model is calibrated (ks_uniform_pvalue); live, its rolling distribution is
                 compared with training's by W1 (adaptive/model_health.py)
    Wasserstein  W1(P, Q) = integral |F_P - F_Q| dx, model-free: the distance between a
                 rolling window of live returns and the training distribution
    binomial     P(X >= k) for X ~ Bin(n, p): VaR exceedances against their nominal rate

Everything here is plain arithmetic on the values it is given, in the order given,
so the backtest and the live loop raise the same alarms at the same steps.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy import stats


class Cusum:
    """One-sided CUSUM on e_t (feed it the excess over the expected value)."""

    def __init__(self, nu: float, h: float, release: float = 0.5):
        if not h > 0 or nu < 0 or not 0 <= release < 1:
            raise ValueError("CUSUM needs h > 0, nu >= 0 and 0 <= release < 1")
        self.nu, self.h, self.release = float(nu), float(h), float(release)
        self.s = 0.0
        self.alarm = False
        self.n_alarms = 0

    def update(self, e: float) -> bool:
        self.s = max(0.0, self.s + float(e) - self.nu)
        if not self.alarm and self.s > self.h:
            self.alarm = True
            self.n_alarms += 1
        elif self.alarm and self.s < self.release * self.h:
            self.alarm = False
        return self.alarm

    def reset(self) -> None:
        self.s = 0.0
        self.alarm = False


def ks_uniform_pvalue(u: npt.ArrayLike) -> float:
    """Kolmogorov–Smirnov p-value of u against U(0, 1)."""
    arr = np.asarray(u, dtype=float)
    if len(arr) == 0:
        return 1.0
    return float(stats.kstest(arr, "uniform").pvalue)


class _Ring:
    """Fixed-size buffer of the last `size` values (memory stays flat however long it runs)."""

    def __init__(self, size: int):
        if size < 1:
            raise ValueError("window must be at least 1")
        self.buf = np.zeros(size)
        self.n = 0

    def push(self, x: float) -> None:
        self.buf[self.n % len(self.buf)] = x
        self.n += 1

    @property
    def full(self) -> bool:
        return self.n >= len(self.buf)

    def values(self) -> npt.NDArray[np.float64]:
        return self.buf.copy() if self.full else self.buf[: self.n].copy()


def wasserstein1(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Exact W1 between two empirical distributions: the integral of |F_a - F_b|."""
    x, y = np.sort(np.asarray(a, dtype=float)), np.sort(np.asarray(b, dtype=float))
    if len(x) == 0 or len(y) == 0:
        raise ValueError("W1 needs two non-empty samples")
    grid = np.concatenate([x, y])
    grid.sort(kind="mergesort")
    widths = np.diff(grid)
    fa = np.searchsorted(x, grid[:-1], side="right") / len(x)
    fb = np.searchsorted(y, grid[:-1], side="right") / len(y)
    return float(np.sum(np.abs(fa - fb) * widths))


QUANTILE_LEVELS = np.linspace(0.0025, 0.9975, 200)


def quantile_sketch(x: npt.ArrayLike, levels: npt.ArrayLike = QUANTILE_LEVELS) -> npt.NDArray[np.float64]:
    """The distribution of x summarised by its quantiles (what a parameter file can carry)."""
    q: npt.NDArray[np.float64] = np.quantile(np.asarray(x, dtype=float), np.asarray(levels, dtype=float))
    return q


def w1_quantiles(qa: npt.ArrayLike, qb: npt.ArrayLike) -> float:
    """W1 = integral over u of |Q_a(u) - Q_b(u)|, from quantiles on the same equally spaced levels."""
    a, b = np.asarray(qa, dtype=float), np.asarray(qb, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("quantile sketches must be 1-d and of the same length")
    return float(np.mean(np.abs(a - b)))


def w1_threshold(
    reference: npt.ArrayLike, window: int, quantile: float = 0.99, n_draws: int = 200, seed: int = 0
) -> float:
    """The `quantile` of W1 between windows drawn from the reference and the reference itself.

    Contiguous blocks keep the reference's own clustering, so the threshold is the
    distance a window of the training distribution itself would reach.
    """
    ref = np.asarray(reference, dtype=float)
    if len(ref) < 2 * window:
        raise ValueError("the reference must hold at least two windows")
    rng = np.random.default_rng(seed)
    q_ref = quantile_sketch(ref)
    starts = rng.integers(0, len(ref) - window, n_draws)
    d = [w1_quantiles(quantile_sketch(ref[s : s + window]), q_ref) for s in starts]
    return float(np.quantile(d, quantile))


class ShiftMonitor:
    """W1 between a rolling window of live values and a reference, every `every` steps.

    The alarm needs `persist` consecutive checks over the threshold and clears at the first
    check under it."""

    def __init__(self, reference_q: Sequence[float], window: int, every: int, threshold: float, persist: int = 1):
        if every < 1 or persist < 1 or not threshold > 0:
            raise ValueError("shift monitor needs every >= 1, persist >= 1 and a positive threshold")
        self.q_ref = np.asarray(reference_q, dtype=float)
        if len(self.q_ref) != len(QUANTILE_LEVELS):
            raise ValueError(f"the reference needs {len(QUANTILE_LEVELS)} quantiles")
        self.ring = _Ring(window)
        self.every, self.threshold, self.persist = every, float(threshold), persist
        self.distance = 0.0
        self.run = 0  # consecutive checks over the threshold
        self.alarm = False

    def update(self, x: float) -> bool:
        self.ring.push(x)
        if self.ring.full and self.ring.n % self.every == 0:
            self.distance = w1_quantiles(quantile_sketch(self.ring.values()), self.q_ref)
            self.run = self.run + 1 if self.distance > self.threshold else 0
            self.alarm = self.run >= self.persist
        return self.alarm


def binomial_tail_pvalue(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Bin(n, p): are there too many exceedances?"""
    if n <= 0 or k <= 0:
        return 1.0
    return float(stats.binom.sf(k - 1, n, p))
