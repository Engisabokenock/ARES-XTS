"""Fill intensity per regime from taker orders (README section 10).

A resting quote delta USDT from the mid is filled when a taker order reaches
it. With reach_s the distance from the mid to the last price of taker order s,
the rate at which orders reach delta is

    lambda(delta) = #{s : reach_s >= delta} / (2 T)          (both sides pooled)

and the Avellaneda-Stoikov model takes lambda(delta) = A exp(-k delta), so

    ln lambda(delta) = ln A - k delta.

The fit buckets delta on a grid, counts per second and solves weighted least
squares on the log-rates with weights equal to the counts (a Poisson count N
has Var(ln N) ~ 1/N). Per regime, every order is counted with the weight
pi_t(i) of regime i at its time and T becomes the expected time spent in
regime i, sum_t pi_t(i) dt; the README's "weights pi_t". If reaches are
exponential the maximum-likelihood estimates are k = 1/mean(reach) and
A = rate; they are reported beside the curve fit as a check of the shape.
Units: delta and reach in USDT, k in 1/USDT, A in 1/s (per side).

The survival model of README section 10 (censoring, queue position) comes with
milestone M11; this exponential curve is the core ring's estimator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_BUCKET_COUNT = 5.0  # weighted orders reaching a bucket for it to enter the fit
MIN_BUCKETS = 3
K_FLOOR = 1e-6  # 1/USDT: the parameter file needs k > 0


@dataclass
class IntensityFit:
    k: float  # 1/USDT
    A: float  # 1/s per side, at delta = 0
    r2: float  # of the weighted log-linear fit
    n_orders: float  # weighted taker orders
    exposure_s: float  # (expected) seconds of observation
    n_buckets: int
    bucket_usdt: float
    k_mle: float
    A_mle: float
    method: str  # "wls", or "mle" when too few buckets for the curve
    deltas: list[float]
    rates: list[float]

    def as_dict(self) -> dict:
        return {
            "k": self.k,
            "A": self.A,
            "r2": self.r2,
            "n_orders": self.n_orders,
            "exposure_s": self.exposure_s,
            "n_buckets": self.n_buckets,
            "bucket_usdt": self.bucket_usdt,
            "k_mle": self.k_mle,
            "A_mle": self.A_mle,
            "method": self.method,
        }


def survival_rates(
    reach: np.ndarray, weights: np.ndarray, exposure_s: float, bucket: float, max_delta: float
) -> tuple[np.ndarray, np.ndarray]:
    """delta grid (0, bucket, 2 bucket, ...) and the weighted count of orders reaching each point."""
    grid = np.arange(0.0, max_delta + 0.5 * bucket, bucket)
    order = np.argsort(reach)
    r, w = reach[order], weights[order]
    tail = np.concatenate([np.cumsum(w[::-1])[::-1], [0.0]])  # tail[i] = sum of w[i:]
    counts = tail[np.searchsorted(r, grid - 1e-12 * max(bucket, 1e-12), side="left")]
    return grid, counts


def fit_intensity(
    reach: np.ndarray,
    exposure_s: float,
    weights: np.ndarray | None = None,
    tick: float = 0.01,
    quantile: float = 0.995,
    n_grid: int = 40,
) -> IntensityFit:
    """Fit lambda(delta) = A exp(-k delta) to taker reaches observed over exposure_s seconds (both sides)."""
    reach = np.maximum(np.asarray(reach, dtype=float), 0.0)
    w = np.ones_like(reach) if weights is None else np.asarray(weights, dtype=float)
    n = float(w.sum())
    if exposure_s <= 0 or n <= 0:
        raise ValueError("need taker orders and a positive exposure")
    mean = float(np.sum(w * reach) / n)
    k_mle = 1.0 / max(mean, 1e-12)
    a_mle = n / (2.0 * exposure_s)
    hi = float(np.quantile(reach, quantile)) if len(reach) > 1 else float(reach.max(initial=0.0))
    bucket = max(tick, hi / n_grid) if hi > 0 else tick
    grid, counts = survival_rates(reach, w, exposure_s, bucket, max(hi, bucket))
    use = counts >= MIN_BUCKET_COUNT
    if use.sum() < MIN_BUCKETS:
        return IntensityFit(
            max(k_mle, K_FLOOR),
            a_mle,
            float("nan"),
            n,
            exposure_s,
            int(use.sum()),
            bucket,
            k_mle,
            a_mle,
            "mle",
            grid.tolist(),
            (counts / (2 * exposure_s)).tolist(),
        )
    d, y, sw = grid[use], np.log(counts[use] / (2.0 * exposure_s)), counts[use]
    X = np.stack([np.ones_like(d), -d], axis=1)
    Wx = X * sw[:, None]
    beta = np.linalg.solve(X.T @ Wx, Wx.T @ y)
    ln_a, k = float(beta[0]), float(beta[1])
    resid = y - X @ beta
    ybar = float(np.sum(sw * y) / sw.sum())
    ss_tot = float(np.sum(sw * (y - ybar) ** 2))
    r2 = 1.0 - float(np.sum(sw * resid**2)) / ss_tot if ss_tot > 0 else float("nan")
    return IntensityFit(
        max(k, K_FLOOR),
        float(np.exp(ln_a)),
        r2,
        n,
        exposure_s,
        int(use.sum()),
        bucket,
        k_mle,
        a_mle,
        "wls",
        grid.tolist(),
        (counts / (2 * exposure_s)).tolist(),
    )


def fit_by_regime(
    reach: np.ndarray, regime_probs: np.ndarray, time_in_regime_s: np.ndarray, tick: float = 0.01
) -> list[IntensityFit]:
    """One intensity curve per regime: orders weighted by pi_t(i) at their time, exposure sum_t pi_t(i) dt.

    regime_probs: (n_orders, K) probabilities of each regime when each order arrived.
    time_in_regime_s: (K,) expected seconds spent in each regime over the same period.
    """
    regime_probs = np.asarray(regime_probs, dtype=float)
    out = []
    for i in range(regime_probs.shape[1]):
        out.append(fit_intensity(reach, float(time_in_regime_s[i]), regime_probs[:, i], tick))
    return out


def simulate_reaches(k: float, A: float, seconds: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Taker orders on both sides with exponential reach: (arrival times in s, reaches in USDT).

    Under this model lambda(delta) = A exp(-k delta) exactly; used by the recovery tests.
    """
    n = rng.poisson(2.0 * A * seconds)
    return np.sort(rng.uniform(0.0, seconds, n)), rng.exponential(1.0 / k, n)
