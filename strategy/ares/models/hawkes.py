"""Multivariate Hawkes process with exponential kernels (README section 6).

    lambda_i(t) = mu_i + sum_j alpha_ij * sum_{u < t, type j} exp(-beta_i (t - u))

The decay beta is shared per row i, which keeps the fit well conditioned and
makes the likelihood split into one independent problem per row:

    ln L_i = sum_{m: k_m = i} ln lambda_i(t_m) - integral_0^T lambda_i(t) dt

For a fixed beta_i, ln L_i is concave in (mu_i, alpha_i.), so each row is fitted
as a 1-D search over beta_i wrapped around a concave inner problem with an
analytic gradient. Stationarity needs the spectral radius of the branching
matrix G_ij = alpha_ij / beta_i below one; if the row fits break it, a joint
constrained refit at fixed beta enforces rho(G) <= rho_max.

The C++ twin of the online intensities is engine/include/ares/hawkes.hpp.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import minimize, minimize_scalar

MU_FLOOR = 1e-10

# Event types used by the market maker (d = 4).
MARKET_BUY, MARKET_SELL, BID_CANCEL, ASK_CANCEL = 0, 1, 2, 3


@dataclass
class HawkesParams:
    mu: np.ndarray  # (d,) background rates, events per second
    alpha: np.ndarray  # (d, d) alpha[i, j]: jump in lambda_i from one type-j event
    beta: np.ndarray  # (d,) decay per row, 1/s

    def __post_init__(self) -> None:
        self.mu = np.asarray(self.mu, dtype=float).copy()
        self.alpha = np.asarray(self.alpha, dtype=float).copy()
        self.beta = np.asarray(self.beta, dtype=float).copy()

    @property
    def dim(self) -> int:
        return len(self.mu)

    @property
    def branching_matrix(self) -> np.ndarray:
        """G_ij = alpha_ij / beta_i: expected type-i children of one type-j event."""
        return self.alpha / self.beta[:, None]

    @property
    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.branching_matrix))))

    def stationary_rates(self) -> np.ndarray:
        """Long-run event rates (I - G)^-1 mu, defined when rho(G) < 1."""
        return np.linalg.solve(np.eye(self.dim) - self.branching_matrix, self.mu)

    def to_dict(self) -> dict:
        return {"mu": self.mu.tolist(), "alpha": self.alpha.tolist(), "beta": self.beta.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> HawkesParams:
        return cls(d["mu"], d["alpha"], d["beta"])


def simulate(p: HawkesParams, T: float, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Ogata thinning. Intensities only decay between events, so the current
    total intensity bounds the intensity until the next accepted event."""
    rng = np.random.default_rng() if rng is None else rng
    d = p.dim
    excite = np.zeros(d)
    t = 0.0
    times: list[float] = []
    types: list[int] = []
    while True:
        lam_bar = float((p.mu + excite).sum())
        w = rng.exponential(1.0 / lam_bar)
        if t + w > T:
            break
        t += w
        excite *= np.exp(-p.beta * w)
        lam = p.mu + excite
        u = rng.random() * lam_bar
        cum = np.cumsum(lam)
        if u <= cum[-1]:
            k = int(np.searchsorted(cum, u))
            times.append(t)
            types.append(k)
            excite += p.alpha[:, k]
    return np.asarray(times), np.asarray(types, dtype=int)


def _row_design(times: np.ndarray, types: np.ndarray, i: int, beta: float, T: float, d: int):
    """For row i at decay beta:
    a[m, j] = sum_{u < t_m, type j} exp(-beta (t_m - u)) at each type-i event m,
    b[j]    = sum_{type-j events} (1 - exp(-beta (T - t))) / beta  (compensator weights).
    """
    s = np.zeros(d)
    last = 0.0
    rows = []
    for t, k in zip(times, types, strict=True):
        s *= np.exp(-beta * (t - last))
        last = t
        if k == i:
            rows.append(s.copy())
        s[k] += 1.0
    a = np.asarray(rows).reshape(-1, d)
    b = np.bincount(types, weights=-np.expm1(-beta * (T - times)) / beta, minlength=d)
    return a, b


def _fit_row_given_beta(a: np.ndarray, b: np.ndarray, T: float, x0: np.ndarray) -> tuple[float, np.ndarray]:
    """Maximise the concave row likelihood over theta = (mu_i, alpha_i.) >= 0."""
    d = a.shape[1]
    X = np.hstack([np.ones((a.shape[0], 1)), a])
    c = np.concatenate([[T], b])

    def f(theta):
        lam = X @ theta
        if np.any(lam <= 0.0):
            return np.inf, np.zeros_like(theta)
        val = np.log(lam).sum() - c @ theta
        grad = X.T @ (1.0 / lam) - c
        return -val, -grad

    bounds = [(MU_FLOOR, None)] + [(0.0, None)] * d
    res = minimize(
        f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-9}
    )
    return -float(res.fun), res.x


def _fit_row(times, types, i: int, T: float, d: int, beta_bounds: tuple[float, float]):
    n_i = int((types == i).sum())
    x0 = np.concatenate([[max(n_i / T * 0.5, MU_FLOOR)], np.full(d, 0.1)])
    cache: dict[float, tuple[float, np.ndarray]] = {}

    def neg(log_beta: float) -> float:
        beta = float(np.exp(log_beta))
        a, b = _row_design(times, types, i, beta, T, d)
        ll, theta = _fit_row_given_beta(a, b, T, x0)
        cache[log_beta] = (ll, theta)
        return -ll

    lo, hi = np.log(beta_bounds[0]), np.log(beta_bounds[1])
    minimize_scalar(neg, bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    best = min(cache, key=lambda k: -cache[k][0])
    ll, theta = cache[best]
    return float(np.exp(best)), theta[0], theta[1:], ll


def loglik(p: HawkesParams, times: np.ndarray, types: np.ndarray, T: float) -> float:
    total = 0.0
    for i in range(p.dim):
        a, b = _row_design(times, types, i, p.beta[i], T, p.dim)
        lam = p.mu[i] + a @ p.alpha[i]
        total += np.log(lam).sum() - p.mu[i] * T - p.alpha[i] @ b
    return float(total)


@dataclass
class HawkesFit:
    params: HawkesParams
    loglik: float
    constrained: bool  # True if the joint rho(G) constraint had to be imposed


def fit(
    times: np.ndarray,
    types: np.ndarray,
    T: float,
    d: int | None = None,
    rho_max: float = 0.99,
    beta_bounds: tuple[float, float] = (1e-2, 1e3),
) -> HawkesFit:
    """Maximum likelihood with alpha, mu >= 0 and rho(G) <= rho_max."""
    times = np.asarray(times, dtype=float)
    types = np.asarray(types, dtype=int)
    d = int(types.max()) + 1 if d is None else d
    mu, alpha, beta = np.zeros(d), np.zeros((d, d)), np.zeros(d)
    ll = 0.0
    for i in range(d):
        beta[i], mu[i], alpha[i], ll_i = _fit_row(times, types, i, T, d, beta_bounds)
        ll += ll_i
    p = HawkesParams(mu, alpha, beta)
    if p.spectral_radius <= rho_max:
        return HawkesFit(p, ll, constrained=False)
    p = _constrained_refit(times, types, T, p, rho_max)
    return HawkesFit(p, loglik(p, times, types, T), constrained=True)


def _constrained_refit(times, types, T, p: HawkesParams, rho_max: float) -> HawkesParams:
    """Joint refit at fixed beta with the stationarity constraint, from a feasible start."""
    d = p.dim
    designs = [_row_design(times, types, i, p.beta[i], T, d) for i in range(d)]
    shrink = rho_max / p.spectral_radius * 0.999
    x0 = np.concatenate([p.mu, (p.alpha * shrink).ravel()])

    def unpack(theta):
        return theta[:d], theta[d:].reshape(d, d)

    def neg_ll(theta):
        mu, alpha = unpack(theta)
        val, grad_mu, grad_alpha = 0.0, np.zeros(d), np.zeros((d, d))
        for i, (a, b) in enumerate(designs):
            lam = mu[i] + a @ alpha[i]
            if np.any(lam <= 0.0):
                return 1e300, np.zeros_like(theta)
            val += np.log(lam).sum() - mu[i] * T - alpha[i] @ b
            grad_mu[i] = (1.0 / lam).sum() - T
            grad_alpha[i] = a.T @ (1.0 / lam) - b
        return -val, -np.concatenate([grad_mu, grad_alpha.ravel()])

    def rho_gap(theta):
        _, alpha = unpack(theta)
        return rho_max - np.max(np.abs(np.linalg.eigvals(alpha / p.beta[:, None])))

    bounds = [(MU_FLOOR, None)] * d + [(0.0, None)] * (d * d)
    res = minimize(
        neg_ll,
        x0,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": rho_gap}],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    theta = res.x if res.success and rho_gap(res.x) >= -1e-9 else x0
    mu, alpha = unpack(theta)
    return HawkesParams(mu, alpha, p.beta)


def time_rescaled_residuals(p: HawkesParams, times: np.ndarray, types: np.ndarray) -> list[np.ndarray]:
    """Compensator increments between consecutive events of each type.

    By the time-rescaling theorem they are i.i.d. Exp(1) when the model is right.
    """
    d = p.dim
    excite = np.zeros(d)
    comp = np.zeros(d)  # Lambda_i(t) accumulated so far
    last_t = 0.0
    last_comp = np.zeros(d)
    out: list[list[float]] = [[] for _ in range(d)]
    for t, k in zip(times, types, strict=True):
        dt = t - last_t
        comp += p.mu * dt + excite * (-np.expm1(-p.beta * dt)) / p.beta
        excite *= np.exp(-p.beta * dt)
        last_t = t
        out[k].append(comp[k] - last_comp[k])
        last_comp[k] = comp[k]
        excite += p.alpha[:, k]
    return [np.asarray(r) for r in out]


def residual_ks_pvalues(p: HawkesParams, times: np.ndarray, types: np.ndarray) -> np.ndarray:
    """Kolmogorov-Smirnov p-value of each type's residuals against Exp(1)."""
    return np.array(
        [stats.kstest(r, "expon").pvalue if len(r) > 1 else np.nan for r in time_rescaled_residuals(p, times, types)]
    )


class HawkesState:
    """O(d) online intensities, mirroring ares::HawkesIntensity in C++."""

    def __init__(self, p: HawkesParams, t0: float = 0.0):
        self.p = p
        self.excite = np.zeros(p.dim)
        self.t = t0

    def advance(self, t: float) -> None:
        if t > self.t:
            self.excite *= np.exp(-self.p.beta * (t - self.t))
            self.t = t

    def on_event(self, t: float, k: int) -> None:
        self.advance(t)
        self.excite += self.p.alpha[:, k]

    def intensity(self) -> np.ndarray:
        return self.p.mu + self.excite

    def sell_toxicity(self) -> float:
        lam = self.intensity()
        return float((lam[MARKET_SELL] + lam[BID_CANCEL]) / (self.p.mu[MARKET_SELL] + self.p.mu[BID_CANCEL]))

    def buy_toxicity(self) -> float:
        lam = self.intensity()
        return float((lam[MARKET_BUY] + lam[ASK_CANCEL]) / (self.p.mu[MARKET_BUY] + self.p.mu[ASK_CANCEL]))
