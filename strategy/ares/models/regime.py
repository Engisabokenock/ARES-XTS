"""Regime-switching jump-diffusion hidden Markov model (README section 5).

Observations x_t are microprice log-returns in basis points over intervals of
length dt seconds. In hidden state i the price follows

    dS = mu_i S dt + sigma_i S dW + S dJ,   J compound Poisson, intensity lam_i, log-jumps N(muJ_i, sigJ_i^2)

so, given n jumps in the interval, x ~ N(mu_i dt + n muJ_i, sigma_i^2 dt + n sigJ_i^2) and the
emission density is a Poisson mixture:

    poisson (default, exact):  L_i(x) = sum_n e^{-lam dt} (lam dt)^n / n!  N(x; mu dt + n muJ, sigma^2 dt + n sigJ^2)
    first_order (design doc):  L_i(x) = (1 - lam dt) N(x; mu dt, .) + lam dt N(x; mu dt + muJ, .),  lam dt <= 0.5

The Poisson sum is truncated where the tail P(N > n_max) < 1e-12 and renormalised.
`jump_approximation_error` quantifies how far first_order is from exact.

Units: mu in bps/s, sigma in bps/sqrt(s), lam in 1/s, mu_j and sigma_j in bps.

Training is Baum-Welch with an ECM M-step. Every conditional block either
maximises the expected complete-data log-likelihood Q in closed form (jump
intensity, drift and jump mean jointly, transitions) or by a numerical search
that is accepted only if it raises Q (the two variances). Each iteration is
therefore a generalised EM step and the log-likelihood never decreases; the
fit records and checks this.

The M-step needs the data only through sufficient statistics per state i and
jump count n (sum of weights, of weight * x and of weight * x^2), the expected
transition counts and the first posterior. `fit_sequences` accumulates them
sequence by sequence, so a fit on weeks of 100 ms returns (separate recorded
segments, never joined across a gap) holds one segment in memory at a time.
`fit` is the one-sequence case.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

LOG_2PI = float(np.log(2.0 * np.pi))
JUMP_MODELS = ("poisson", "first_order")
MAX_JUMP_PROB = 0.5  # first_order: cap on lam * dt
MAX_LAMBDA_DT = 5.0  # poisson: cap on lam * dt (expected jumps per interval)
LAMBDA_DT_FLOOR = 1e-10
POISSON_TAIL = 1e-12
MAX_JUMPS_CAP = 30
SIGMA_FLOOR = 1e-6


class ConvergenceWarning(UserWarning):
    """Baum-Welch stopped at max_iter before the likelihood converged."""


@dataclass
class JumpHMMParams:
    mu: np.ndarray
    sigma: np.ndarray
    lam: np.ndarray
    mu_j: np.ndarray
    sigma_j: np.ndarray
    A: np.ndarray
    pi0: np.ndarray
    dt: float = 0.1
    jump_model: str = "poisson"

    def __post_init__(self) -> None:
        for name in ("mu", "sigma", "lam", "mu_j", "sigma_j", "pi0"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=float).copy())
        self.A = np.asarray(self.A, dtype=float).reshape(len(self.sigma), len(self.sigma)).copy()
        if self.jump_model not in JUMP_MODELS:
            raise ValueError(f"jump_model must be one of {JUMP_MODELS}")

    @property
    def n_states(self) -> int:
        return len(self.sigma)

    def copy(self, **changes) -> JumpHMMParams:
        d = dict(
            mu=self.mu,
            sigma=self.sigma,
            lam=self.lam,
            mu_j=self.mu_j,
            sigma_j=self.sigma_j,
            A=self.A,
            pi0=self.pi0,
            dt=self.dt,
            jump_model=self.jump_model,
        )
        d.update(changes)
        return JumpHMMParams(**d)

    def permuted(self, order) -> JumpHMMParams:
        o = np.asarray(order)
        return self.copy(
            mu=self.mu[o],
            sigma=self.sigma[o],
            lam=self.lam[o],
            mu_j=self.mu_j[o],
            sigma_j=self.sigma_j[o],
            A=self.A[np.ix_(o, o)],
            pi0=self.pi0[o],
        )

    def sorted_by_sigma(self) -> JumpHMMParams:
        """State 0 is always the calmest, the last state the most violent."""
        return self.permuted(np.argsort(self.sigma))

    def stationary(self) -> np.ndarray:
        w, v = np.linalg.eig(self.A.T)
        s = np.real(v[:, np.argmin(np.abs(w - 1.0))])
        return s / s.sum()

    def mean_dwell_s(self) -> np.ndarray:
        """Expected time spent in each state per visit: dt / (1 - A_ii)."""
        stay = np.clip(np.diag(self.A), 0.0, 1.0 - 1e-15)
        return self.dt / (1.0 - stay)

    def to_dict(self) -> dict:
        return {
            "mu": self.mu.tolist(),
            "sigma": self.sigma.tolist(),
            "lam": self.lam.tolist(),
            "mu_j": self.mu_j.tolist(),
            "sigma_j": self.sigma_j.tolist(),
            "A": self.A.tolist(),
            "pi0": self.pi0.tolist(),
            "dt": self.dt,
            "jump_model": self.jump_model,
        }

    @classmethod
    def from_dict(cls, d: dict) -> JumpHMMParams:
        return cls(
            d["mu"],
            d["sigma"],
            d["lam"],
            d["mu_j"],
            d["sigma_j"],
            d["A"],
            d["pi0"],
            d.get("dt", 0.1),
            d.get("jump_model", "poisson"),
        )


# ---------------------------------------------------------------- emission


def _log_normal(x, mean, var):
    return -0.5 * (LOG_2PI + np.log(var) + (x - mean) ** 2 / var)


def max_jumps(p: JumpHMMParams) -> int:
    """Number of jump terms kept: 1 for first_order; for poisson, until P(N > n) < 1e-12."""
    if p.jump_model == "first_order":
        return 1
    lam_dt = float(np.clip(np.max(p.lam) * p.dt, LAMBDA_DT_FLOOR, MAX_LAMBDA_DT))
    n = 1
    while n < MAX_JUMPS_CAP and stats.poisson.sf(n, lam_dt) > POISSON_TAIL:
        n += 1
    return n


def jump_log_weights(p: JumpHMMParams, n_max: int | None = None) -> np.ndarray:
    """log P(n jumps in the interval) per state, shape (K, n_max + 1)."""
    if p.jump_model == "first_order":
        pj = np.clip(p.lam * p.dt, LAMBDA_DT_FLOOR, MAX_JUMP_PROB)
        return np.stack([np.log1p(-pj), np.log(pj)], axis=1)
    n_max = max_jumps(p) if n_max is None else n_max
    lam_dt = np.clip(p.lam * p.dt, LAMBDA_DT_FLOOR, MAX_LAMBDA_DT)[:, None]
    n = np.arange(n_max + 1)[None, :]
    logw = n * np.log(lam_dt) - lam_dt - gammaln(n + 1)
    return logw - logsumexp(logw, axis=1, keepdims=True)  # truncated Poisson, renormalised


def component_moments(p: JumpHMMParams, n_max: int) -> tuple[np.ndarray, np.ndarray]:
    n = np.arange(n_max + 1)[None, :]
    mean = p.mu[:, None] * p.dt + n * p.mu_j[:, None]
    var = p.sigma[:, None] ** 2 * p.dt + n * p.sigma_j[:, None] ** 2
    return mean, var


def log_components(x: np.ndarray, p: JumpHMMParams) -> np.ndarray:
    """log [P(n jumps) N(x; mean_n, var_n)] per (t, state, n), shape (T, K, n_max + 1)."""
    logw = jump_log_weights(p)
    mean, var = component_moments(p, logw.shape[1] - 1)
    x = np.asarray(x, dtype=float)[:, None, None]
    return logw[None] + _log_normal(x, mean[None], var[None])


def log_emission(x: np.ndarray, p: JumpHMMParams) -> np.ndarray:
    return logsumexp(log_components(x, p), axis=2)


def emission_density(x: np.ndarray, p: JumpHMMParams) -> np.ndarray:
    return np.exp(log_emission(x, p))


def jump_approximation_error(p: JumpHMMParams, state: int, n_grid: int = 200_001) -> dict:
    """How far the first-order (zero-or-one jump) emission is from the exact Poisson one for a state.

    Reports the jump-count probabilities under both and the total-variation
    distance between the two densities (0 = identical, 1 = disjoint).
    """
    lam_dt = float(p.lam[state] * p.dt)
    one = p.permuted([state]).copy(A=[[1.0]], pi0=[1.0])
    exact, approx = one.copy(jump_model="poisson"), one.copy(jump_model="first_order")
    sd = np.sqrt(one.sigma[0] ** 2 * p.dt + max(1.0, 10 * lam_dt) * one.sigma_j[0] ** 2)
    center = one.mu[0] * p.dt + lam_dt * one.mu_j[0]
    grid = np.linspace(center - 30 * sd, center + 30 * sd, n_grid)
    f, g = emission_density(grid, exact)[:, 0], emission_density(grid, approx)[:, 0]
    p1 = min(lam_dt, MAX_JUMP_PROB)
    return {
        "lam_dt": lam_dt,
        "p_zero_exact": float(np.exp(-lam_dt)),
        "p_zero_first_order": 1.0 - p1,
        "p_one_exact": float(lam_dt * np.exp(-lam_dt)),
        "p_one_first_order": p1,
        "p_two_or_more_exact": float(stats.poisson.sf(1, lam_dt)),
        "tv_distance": float(0.5 * np.trapezoid(np.abs(f - g), grid)),
    }


# ---------------------------------------------------------------- filtering


def _scaled(logB: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = logB.max(axis=1)
    return np.exp(logB - m[:, None]), m


def _check_x(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("observations must be a 1-D array")
    if not np.all(np.isfinite(x)):
        raise ValueError("observations contain NaN or infinite values")
    return x


# The two time-step loops run in the C++ engine library when it is built
# (engine/include/ares/hmm.hpp, about 100x faster on a full day); the Python
# loops below are the reference it is tested against, and the fallback.
USE_NATIVE = True
_native_lib: object = False  # False: not looked for yet; None: unavailable


def _native():
    global _native_lib
    if not USE_NATIVE:
        return None
    if _native_lib is False:
        from ares.core.engine import Library, find_library

        try:
            _native_lib = Library() if find_library() is not None else None
        except (OSError, RuntimeError) as e:  # stale build: different ABI or layout
            warnings.warn(f"C++ engine library unusable, HMM runs in Python: {e}", stacklevel=2)
            _native_lib = None
    return _native_lib


def _forward_py(B: np.ndarray, pi0: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T, K = B.shape
    alpha = np.empty((T, K))
    c = np.empty(T)
    pred = pi0
    for t in range(T):
        a = pred * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
        pred = alpha[t] @ A
    return alpha, c


def _backward_py(B: np.ndarray, A: np.ndarray, c: np.ndarray) -> np.ndarray:
    T, K = B.shape
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[t + 1] * beta[t + 1]) / c[t + 1]
    return beta


def _forward(B: np.ndarray, pi0: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """alpha[t] = B[t] * pred[t] / c[t], pred[0] = pi0, pred[t+1] = alpha[t] A."""
    lib = _native()
    if lib is not None and len(B):
        from ares.core.engine import ERR_VALIDATION, EngineError

        try:
            return lib.hmm_forward(B, pi0, A)
        except EngineError as e:
            if e.status != ERR_VALIDATION:
                raise
            # A step no state explains: the Python loop gives the same NaN/inf result as before.
    return _forward_py(B, pi0, A)


def _backward(B: np.ndarray, A: np.ndarray, c: np.ndarray) -> np.ndarray:
    lib = _native()
    if lib is not None and len(B) and np.all(c > 0):
        return lib.hmm_backward(B, A, c)
    return _backward_py(B, A, c)


def forward_filter(x: np.ndarray, p: JumpHMMParams, logB: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Causal regime probabilities pi_t(j) ∝ L_j(x_t) sum_i pi_{t-1}(i) A_ij, and the log-likelihood.

    pi0 is the distribution of z_0, so the prediction for t = 0 is pi0. Each
    step is normalised and the log normalisers summed, so nothing underflows.
    """
    x = _check_x(x)
    B, m = _scaled(log_emission(x, p) if logB is None else logB)
    alpha, c = _forward(B, p.pi0, p.A)
    return alpha, float(np.log(c).sum() + m.sum())


def loglik(x: np.ndarray, p: JumpHMMParams) -> float:
    return forward_filter(x, p)[1]


def forward_backward(x: np.ndarray, p: JumpHMMParams, logB: np.ndarray | None = None):
    """Smoothed posteriors gamma (T, K), expected transition counts xi (K, K) and the log-likelihood."""
    x = _check_x(x)
    B, m = _scaled(log_emission(x, p) if logB is None else logB)
    A = p.A
    alpha, c = _forward(B, p.pi0, A)
    beta = _backward(B, A, c)
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    M = (B[1:] * beta[1:]) / c[1:, None]
    xi = A * (alpha[:-1].T @ M)
    return gamma, xi, float(np.log(c).sum() + m.sum())


class OnlineRegimeFilter:
    """One causal filter step per 100 ms interval: pi_t(j) ∝ L_j(x_t) sum_i pi_{t-1}(i) A_ij.

    The step works in probability space with everything that does not depend on
    x precomputed (log weights of each jump count, component means, 1/(2 var)
    and log normalisers), so a step is one K x (n_max + 1) exponential, a K x K
    product and a normalisation (README target: under 50 us; see
    tests/test_regime.py::test_filter_step_is_fast). The emission row is scaled
    by its maximum before exponentiating and the posterior renormalised each
    step, so nothing underflows. If every state assigns the observation zero
    probability after scaling (only possible with exact zeros in A), the step
    falls back to log space.
    """

    def __init__(self, params: JumpHMMParams, pi: np.ndarray | None = None):
        self.params = params
        logw = jump_log_weights(params)
        mean, var = component_moments(params, logw.shape[1] - 1)
        self._mean = mean
        self._coef = logw - 0.5 * (LOG_2PI + np.log(var))
        self._inv2v = 0.5 / var
        self._A = np.ascontiguousarray(params.A, dtype=float)
        self._logA = np.log(np.maximum(params.A, 1e-300))
        start = params.pi0 if pi is None else np.asarray(pi, float)
        self._pi = np.asarray(start, dtype=float) / float(np.sum(start))
        self._started = pi is not None

    @property
    def pi(self) -> np.ndarray:
        return self._pi.copy()

    def _pred(self) -> np.ndarray:
        return self._pi @ self._A if self._started else self._pi

    def _log_emission_row(self, x: float) -> tuple[np.ndarray, float]:
        """L_j(x) / exp(m) per state and the scale m (so log L_j = log row_j + m)."""
        d = x - self._mean
        z = self._coef - d * d * self._inv2v
        m = float(z.max())
        return np.exp(z - m).sum(axis=1), m

    def step(self, x: float) -> np.ndarray:
        row, m = self._log_emission_row(float(x))
        post = self._pred() * row
        c = float(post.sum())
        if not (c > 0.0 and np.isfinite(c)):
            log_pred = (
                logsumexp(np.log(np.maximum(self._pi, 1e-300))[:, None] + self._logA, axis=0)
                if self._started
                else np.log(np.maximum(self._pi, 1e-300))
            )
            lp = log_pred + log_emission(np.array([x]), self.params)[0]
            post = np.exp(lp - logsumexp(lp))
            c = 1.0
        self._pi = post / c
        self._started = True
        return self._pi.copy()

    def predictive_logpdf(self, x: float) -> float:
        """log p(x_t | x_{1:t-1}); its negative is the prequential log-loss of README section 15."""
        row, m = self._log_emission_row(float(x))
        c = float((self._pred() * row).sum())
        if c > 0.0 and np.isfinite(c):
            return float(np.log(c) + m)
        log_pred = np.log(np.maximum(self._pred(), 1e-300))
        return float(logsumexp(log_pred + log_emission(np.array([x]), self.params)[0]))


# ---------------------------------------------------------------- simulation


def simulate(p: JumpHMMParams, n: int, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Draw n intervals from the model: returns (x in bps, true states)."""
    rng = np.random.default_rng() if rng is None else rng
    K = p.n_states
    z = np.empty(n, dtype=int)
    z[0] = rng.choice(K, p=p.pi0)
    cum = np.cumsum(p.A, axis=1)
    u = rng.random(n)
    for t in range(1, n):
        z[t] = min(int(np.searchsorted(cum[z[t - 1]], u[t])), K - 1)
    lam_dt = (p.lam * p.dt)[z]
    if p.jump_model == "first_order":
        jumps = (rng.random(n) < np.minimum(lam_dt, MAX_JUMP_PROB)).astype(float)
    else:
        jumps = rng.poisson(lam_dt).astype(float)
    x = p.mu[z] * p.dt + p.sigma[z] * np.sqrt(p.dt) * rng.standard_normal(n)
    x += jumps * p.mu_j[z] + np.sqrt(jumps) * p.sigma_j[z] * rng.standard_normal(n)
    return x, z


# ---------------------------------------------------------------- estimation


def _robust_scale(x: np.ndarray) -> float:
    """Per-interval scale from the non-zero returns (100 ms microprice returns are often exactly 0)."""
    nz = x[x != 0.0]
    if len(nz) < 10:
        return max(float(np.std(x)), 1e-6)
    mad = float(np.median(np.abs(nz - np.median(nz)))) * 1.4826
    return mad if mad > 0 else max(float(np.std(nz)), 1e-6)


def default_sigma_floor(x: np.ndarray, dt: float) -> float:
    """Lower bound on diffusive sigma: 2% of the sample's scale.

    Without it a state can collapse onto the many exact-zero returns and the
    likelihood becomes unbounded.
    """
    return max(SIGMA_FLOOR, 0.02 * float(np.std(x)) / np.sqrt(dt))


def default_init(x: np.ndarray, n_states: int = 3, dt: float = 0.1, jump_model: str = "poisson") -> JumpHMMParams:
    """Generic starting point: spread the diffusive volatilities around the sample scale."""
    x = np.asarray(x, dtype=float)
    scale = _robust_scale(x) / np.sqrt(dt)
    mult = np.geomspace(0.6, 6.0, n_states) if n_states > 1 else np.array([1.0])
    if n_states == 1:
        A = np.ones((1, 1))
    else:
        A = np.full((n_states, n_states), 0.02 / (n_states - 1))
        np.fill_diagonal(A, 0.98)
    return JumpHMMParams(
        mu=np.zeros(n_states),
        sigma=scale * mult,
        lam=np.geomspace(0.05, 1.0, n_states) if n_states > 1 else np.array([0.2]),
        mu_j=np.zeros(n_states),
        sigma_j=scale * np.sqrt(dt) * mult * 3.0,
        A=A,
        pi0=np.full(n_states, 1.0 / n_states),
        dt=dt,
        jump_model=jump_model,
    )


def random_init(x: np.ndarray, n_states: int, dt: float, jump_model: str, rng: np.random.Generator) -> JumpHMMParams:
    """A perturbed default start, for multi-start identifiability checks."""
    p = default_init(x, n_states, dt, jump_model)
    K = n_states
    A = rng.dirichlet(np.ones(K), size=K) * 0.1 if K > 1 else np.zeros((1, 1))
    np.fill_diagonal(A, 0.0)
    stay = rng.uniform(0.9, 0.995, K) if K > 1 else np.ones(1)
    A = A / np.maximum(A.sum(axis=1, keepdims=True), 1e-300) * (1.0 - stay)[:, None]
    np.fill_diagonal(A, stay)
    return p.copy(
        sigma=np.sort(p.sigma * np.exp(rng.normal(0.0, 0.4, K))),
        lam=p.lam * np.exp(rng.normal(0.0, 0.7, K)),
        sigma_j=p.sigma_j * np.exp(rng.normal(0.0, 0.4, K)),
        A=A,
    )


@dataclass
class FitResult:
    params: JumpHMMParams
    loglik_history: list[float] = field(default_factory=list)
    # loglik + transition log-prior: what each EM step raises (equal to loglik when the prior is 0)
    objective_history: list[float] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False
    monotone: bool = True  # no iteration decreased the objective (beyond rounding)
    max_decrease: float = 0.0
    sigma_floor: float = 0.0
    occupancy: np.ndarray = field(default_factory=lambda: np.zeros(0))  # expected intervals per state
    expected_jumps: np.ndarray = field(default_factory=lambda: np.zeros(0))  # expected jumps per state

    @property
    def loglik(self) -> float:
        return self.loglik_history[-1]


def _e_step(x: np.ndarray, p: JumpHMMParams):
    lc = log_components(x, p)
    le = logsumexp(lc, axis=2)
    gamma, xi, ll = forward_backward(x, p, logB=le)
    R = np.exp(lc - le[..., None])  # posterior over the jump count, given the state
    return gamma, xi, ll, R


@dataclass
class SuffStats:
    """What the M-step needs from the data, summed over sequences.

    S0, S1, S2 have shape (K, n_max + 1): for state i and jump count n, the sums
    over t of w = gamma_t(i) P(n | x_t, i), of w x_t and of w x_t^2.
    """

    S0: np.ndarray
    S1: np.ndarray
    S2: np.ndarray
    xi: np.ndarray  # expected transition counts (K, K)
    gamma0: np.ndarray  # sum over sequences of the first posterior (K,)
    occupancy: np.ndarray  # expected intervals per state (K,)
    loglik: float = 0.0
    n_obs: int = 0
    n_seq: int = 0

    @classmethod
    def zeros(cls, k: int, n_comp: int) -> SuffStats:
        z = np.zeros((k, n_comp))
        return cls(z.copy(), z.copy(), z.copy(), np.zeros((k, k)), np.zeros(k), np.zeros(k))

    def add(self, x: np.ndarray, p: JumpHMMParams) -> None:
        gamma, xi, ll, R = _e_step(x, p)
        W = gamma[:, :, None] * R  # (T, K, n_max + 1)
        self.S0 += W.sum(axis=0)
        self.S1 += np.einsum("tkn,t->kn", W, x)
        self.S2 += np.einsum("tkn,t->kn", W, x * x)
        self.xi += xi
        self.gamma0 += gamma[0]
        self.occupancy += gamma.sum(axis=0)
        self.loglik += ll
        self.n_obs += len(x)
        self.n_seq += 1

    @property
    def expected_jumps(self) -> np.ndarray:
        return self.S0 @ np.arange(self.S0.shape[1], dtype=float)


def _accumulate(xs: list[np.ndarray], p: JumpHMMParams) -> SuffStats:
    st = SuffStats.zeros(p.n_states, max_jumps(p) + 1)
    for x in xs:
        st.add(x, p)
    return st


def _m_step_stats(p: JumpHMMParams, st: SuffStats, sigma_floor: float, transition_prior: float = 0.0) -> JumpHMMParams:
    new = p.copy()
    dt = p.dt
    n_max = st.S0.shape[1] - 1
    n = np.arange(n_max + 1, dtype=float)
    sj_floor = max(1e-3, sigma_floor * np.sqrt(dt))
    for i in range(p.n_states):
        Wn, S1, S2 = st.S0[i], st.S1[i], st.S2[i]
        Wt = Wn.sum()
        if Wt < 1e-9:
            continue  # state unused: keep its parameters

        # Jump intensity: exact maximiser, clipped to the feasible range (Q is concave in it).
        if p.jump_model == "first_order":
            new.lam[i] = np.clip(Wn[1] / Wt, LAMBDA_DT_FLOOR, MAX_JUMP_PROB) / dt
        else:
            new.lam[i] = np.clip((n @ Wn) / Wt, LAMBDA_DT_FLOOR, MAX_LAMBDA_DT) / dt

        # Drift and jump mean given the variances: weighted least squares of x on (1, n).
        s, j = new.sigma[i] ** 2, new.sigma_j[i] ** 2
        v = s * dt + n * j
        jumps_seen = Wn[1:].sum() > 1e-6
        wsum, wn, wn2 = (Wn / v).sum(), (Wn * n / v).sum(), (Wn * n * n / v).sum()
        bx, bnx = (S1 / v).sum(), (S1 * n / v).sum()
        det = wsum * wn2 - wn * wn
        if jumps_seen and det > 1e-12 * max(wsum * wn2, 1e-300):
            mdt = (bx * wn2 - bnx * wn) / det
            new.mu_j[i] = (wsum * bnx - wn * bx) / det
        else:
            mdt = (bx - new.mu_j[i] * wn) / wsum
        new.mu[i] = mdt / dt

        # Variances given the means. Q depends on the data only through
        # D_n = sum_t W_tn (x_t - mean_n)^2 = S2 - 2 mean S1 + mean^2 S0.
        mean = mdt + n * new.mu_j[i]
        D = np.maximum(S2 - 2.0 * mean * S1 + mean * mean * Wn, 0.0)

        def neg_q(theta: np.ndarray, Wn: np.ndarray = Wn, D: np.ndarray = D) -> tuple[float, np.ndarray]:
            ss, jj = np.exp(theta[0]), np.exp(theta[1])
            vv = ss * dt + n * jj
            q = -0.5 * np.sum(Wn * np.log(vv) + D / vv)
            dq_dv = -0.5 * (Wn / vv - D / vv**2)
            return -q, -np.array([np.sum(dq_dv * dt) * ss, np.sum(dq_dv * n) * jj])

        cur = np.array([np.log(max(s, sigma_floor**2)), np.log(max(j, sj_floor**2))])
        lo = [2 * np.log(sigma_floor), 2 * np.log(sj_floor) if jumps_seen else cur[1]]
        hi = [None, None if jumps_seen else cur[1]]
        res = minimize(neg_q, cur, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi, strict=True)))
        if res.fun < neg_q(cur)[0]:
            new.sigma[i] = np.sqrt(np.exp(res.x[0]))
            new.sigma_j[i] = np.sqrt(np.exp(res.x[1]))

    # MAP under a Dirichlet(1 + c) prior on each row: c pseudo-transitions to every state, so
    # no transition is estimated as impossible just because the training data never showed it
    # (A_ij >= c / (n_i + K c)); with c = 0 this is the maximum-likelihood update.
    counts = st.xi + transition_prior
    rows = counts.sum(axis=1, keepdims=True)
    new.A = np.where(rows > 1e-12, counts / np.maximum(rows, 1e-300), p.A)  # unvisited rows keep their old values
    new.pi0 = st.gamma0 / st.gamma0.sum()
    return new


def _m_step(x, p: JumpHMMParams, gamma, xi, R, sigma_floor: float, transition_prior: float = 0.0) -> JumpHMMParams:
    """One-sequence M-step from E-step outputs (kept for callers of the original interface)."""
    W = gamma[:, :, None] * R
    st = SuffStats(
        W.sum(axis=0),
        np.einsum("tkn,t->kn", W, x),
        np.einsum("tkn,t->kn", W, x * x),
        xi,
        gamma[0].copy(),
        gamma.sum(axis=0),
    )
    return _m_step_stats(p, st, sigma_floor, transition_prior)


def _check_sequences(xs) -> list[np.ndarray]:
    if isinstance(xs, np.ndarray) and xs.ndim == 1:
        raise TypeError("fit_sequences takes a list of 1-D arrays; use fit() for one array")
    out = [_check_x(x) for x in xs]
    out = [x for x in out if len(x) > 0]
    if not out:
        raise ValueError("no observations")
    return out


def fit_sequences(
    xs: list[np.ndarray],
    init: JumpHMMParams | None = None,
    n_states: int = 3,
    dt: float = 0.1,
    jump_model: str = "poisson",
    max_iter: int = 300,
    tol: float = 1e-7,
    sigma_floor: float | None = None,
    transition_prior: float = 1.0,
    verbose: bool = False,
    warn: bool = True,
) -> FitResult:
    """Baum-Welch (ECM) over independent sequences that share one model.

    Each sequence starts from pi0 (estimated as the average first posterior).
    Stops when the per-observation gain in the objective falls below tol.

    transition_prior c adds c pseudo-transitions from each state to every state (a Dirichlet
    prior), so the objective is loglik + c sum log A_ij. One pseudo-count is negligible against
    a day of 100 ms intervals, but it keeps a regime the training day never entered from some
    state reachable by the live filter.
    """
    if transition_prior < 0:
        raise ValueError("transition_prior must be >= 0")
    xs = _check_sequences(xs)
    n_total = sum(len(x) for x in xs)
    allx = np.concatenate(xs) if len(xs) > 1 else xs[0]
    p = default_init(allx, n_states, dt, jump_model) if init is None else init.copy()
    if n_total < 20 * p.n_states:
        raise ValueError(f"need at least {20 * p.n_states} observations for {p.n_states} states")
    floor = default_sigma_floor(allx, p.dt) if sigma_floor is None else sigma_floor
    del allx
    p = p.copy(sigma=np.maximum(p.sigma, floor))
    result = FitResult(params=p, sigma_floor=floor)
    prev = -np.inf
    st = None
    for it in range(max_iter + 1):
        st = _accumulate(xs, p)
        ll = st.loglik
        obj = ll + (transition_prior * float(np.sum(np.log(np.maximum(p.A, 1e-300)))) if transition_prior else 0.0)
        result.loglik_history.append(ll)
        result.objective_history.append(obj)
        if verbose:
            print(f"iter {it:3d}  loglik {ll:.6f}  objective {obj:.6f}")
        if np.isfinite(prev):
            drop = prev - obj
            if drop > 1e-8 * abs(prev):
                result.monotone = False
            result.max_decrease = max(result.max_decrease, drop)
            if (obj - prev) / n_total < tol:
                result.converged = True
                break
        if it == max_iter:
            break
        prev = obj
        p = _m_step_stats(p, st, floor, transition_prior)
        result.n_iter = it + 1

    assert st is not None
    order = np.argsort(p.sigma)
    result.params = p.permuted(order)
    result.occupancy, result.expected_jumps = st.occupancy[order], st.expected_jumps[order]
    if not result.converged and warn:
        gain = (result.objective_history[-1] - result.objective_history[-2]) / n_total
        warnings.warn(
            f"Baum-Welch did not converge in {max_iter} iterations (last gain {gain:.2e} per obs)",
            ConvergenceWarning,
            stacklevel=2,
        )
    return result


def fit(
    x: np.ndarray,
    init: JumpHMMParams | None = None,
    n_states: int = 3,
    dt: float = 0.1,
    jump_model: str = "poisson",
    max_iter: int = 300,
    tol: float = 1e-7,
    sigma_floor: float | None = None,
    transition_prior: float = 1.0,
    verbose: bool = False,
    warn: bool = True,
) -> FitResult:
    """Baum-Welch (ECM) on one sequence; see fit_sequences."""
    x = _check_x(x)
    if len(x) < 20 * (init.n_states if init is not None else n_states):
        raise ValueError(f"need at least {20 * (init.n_states if init is not None else n_states)} observations")
    with warnings.catch_warnings():
        if not warn:
            warnings.simplefilter("ignore", ConvergenceWarning)
        res = fit_sequences(
            [x], init, n_states, dt, jump_model, max_iter, tol, sigma_floor, transition_prior, verbose, warn=False
        )
    if not res.converged and warn:
        gain = (res.objective_history[-1] - res.objective_history[-2]) / len(x)
        warnings.warn(
            f"Baum-Welch did not converge in {max_iter} iterations (last gain {gain:.2e} per obs)",
            ConvergenceWarning,
            stacklevel=2,
        )
    return res


# ---------------------------------------------------------------- identifiability and selection


@dataclass
class MultiStartResult:
    best: FitResult
    logliks: list[float]
    n_agreeing: int  # starts that reached the best likelihood (within tolerance)
    sigma_spread: float  # max relative sigma difference among those starts
    lam_spread: float  # same for the jump intensity


def fit_multistart(
    x: np.ndarray,
    n_starts: int = 5,
    n_states: int = 3,
    dt: float = 0.1,
    jump_model: str = "poisson",
    rng: np.random.Generator | None = None,
    ll_tol: float | None = None,
    **fit_kw,
) -> MultiStartResult:
    """Fit from the default start plus random starts. Agreement of the starts that reach the
    best likelihood is evidence the states are identifiable rather than arbitrary labels."""
    return fit_multistart_sequences([_check_x(x)], n_starts, n_states, dt, jump_model, rng, ll_tol, **fit_kw)


def fit_multistart_sequences(
    xs: list[np.ndarray],
    n_starts: int = 20,
    n_states: int = 3,
    dt: float = 0.1,
    jump_model: str = "poisson",
    rng: np.random.Generator | None = None,
    ll_tol: float | None = None,
    **fit_kw,
) -> MultiStartResult:
    """fit_multistart over several sequences: the default start plus n_starts - 1 random ones."""
    rng = np.random.default_rng(0) if rng is None else rng
    xs = _check_sequences(xs)
    allx = np.concatenate(xs)
    inits = [default_init(allx, n_states, dt, jump_model)] + [
        random_init(allx, n_states, dt, jump_model, rng) for _ in range(n_starts - 1)
    ]
    fit_kw.setdefault("sigma_floor", default_sigma_floor(allx, dt))
    del allx
    results = [fit_sequences(xs, init=p0, warn=False, **fit_kw) for p0 in inits]
    best = max(results, key=lambda r: r.loglik)
    tol = max(1.0, 1e-5 * abs(best.loglik)) if ll_tol is None else ll_tol
    near = [r for r in results if best.loglik - r.loglik <= tol]

    def spread(attr: str) -> float:
        return max(float(np.max(np.abs(getattr(r.params, attr) / getattr(best.params, attr) - 1.0))) for r in near)

    return MultiStartResult(best, [r.loglik for r in results], len(near), spread("sigma"), spread("lam"))


def out_of_sample_loglik(x_train: np.ndarray, x_test: np.ndarray, p: JumpHMMParams) -> float:
    """Per-observation log-likelihood of x_test, filtering on from the end of x_train."""
    alpha, _ = forward_filter(x_train, p)
    return loglik(x_test, p.copy(pi0=alpha[-1] @ p.A)) / len(x_test)


def select_n_states(
    x: np.ndarray, candidates=(1, 2, 3, 4), train_frac: float = 0.7, tol: float = 1e-3, **fit_kw
) -> dict:
    """Choose the number of regimes by out-of-sample likelihood on a later, unseen stretch.

    Picks the smallest K whose out-of-sample log-likelihood per observation is
    within `tol` nats of the best: extra states must earn their keep.
    """
    x = _check_x(x)
    cut = int(len(x) * train_frac)
    tr, te = x[:cut], x[cut:]
    rows = []
    for k in candidates:
        r = fit(tr, n_states=k, warn=False, **fit_kw)
        n_params = 5 * k + k * (k - 1)  # per-state (mu, sigma, lam, muJ, sigJ) + free transitions
        rows.append(
            {
                "n_states": k,
                "train_loglik": r.loglik,
                "oos_loglik_per_obs": out_of_sample_loglik(tr, te, r.params),
                "bic": -2 * r.loglik + n_params * np.log(len(tr)),
                "converged": r.converged,
                "fit": r,
            }
        )
    best = max(row["oos_loglik_per_obs"] for row in rows)
    selected = min(row["n_states"] for row in rows if row["oos_loglik_per_obs"] >= best - tol)
    return {"table": rows, "selected": selected}


def sequences_loglik(xs: list[np.ndarray], p: JumpHMMParams, start: np.ndarray | None = None) -> float:
    """Total log-likelihood of independent sequences, each filtered from `start` (default: stationary)."""
    q = p.copy(pi0=p.stationary() if start is None else start)
    return float(sum(loglik(x, q) for x in xs if len(x)))


def select_n_states_sequences(
    train: list[np.ndarray], test: list[np.ndarray], candidates=(2, 3, 4), tol: float = 1e-3, **fit_kw
) -> dict:
    """Choose K by out-of-sample log-likelihood on held-out sequences (later recordings).

    Each held-out sequence is filtered from the fitted model's stationary
    distribution. Picks the smallest K within `tol` nats per observation of the
    best: extra states must earn their keep.
    """
    train, test = _check_sequences(train), _check_sequences(test)
    n_train, n_test = sum(map(len, train)), sum(map(len, test))
    rows = []
    for k in candidates:
        r = fit_sequences(train, n_states=k, warn=False, **fit_kw)
        n_params = 5 * k + k * (k - 1)
        rows.append(
            {
                "n_states": k,
                "train_loglik": r.loglik,
                "train_loglik_per_obs": r.loglik / n_train,
                "oos_loglik_per_obs": sequences_loglik(test, r.params) / n_test,
                "bic": -2 * r.loglik + n_params * np.log(n_train),
                "converged": r.converged,
                "n_iter": r.n_iter,
                "fit": r,
            }
        )
    best = max(row["oos_loglik_per_obs"] for row in rows)
    selected = min(row["n_states"] for row in rows if row["oos_loglik_per_obs"] >= best - tol)
    return {"table": rows, "selected": selected, "n_train": n_train, "n_test": n_test}


def state_overlap(p: JumpHMMParams, n_grid: int = 100_001) -> np.ndarray:
    """Overlap coefficient of each pair of state emission densities: integral of min(L_i, L_j).

    Near 1 means two states describe the same returns and cannot be told apart.
    """
    sd = np.sqrt(p.sigma**2 * p.dt + np.maximum(1.0, p.lam * p.dt * 5) * p.sigma_j**2)
    span = 12 * sd.max()
    grid = np.linspace(-span + p.mu.min() * p.dt, span + p.mu.max() * p.dt, n_grid)
    dens = emission_density(grid, p)
    K = p.n_states
    out = np.ones((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            out[i, j] = out[j, i] = float(np.trapezoid(np.minimum(dens[:, i], dens[:, j]), grid))
    return out


UNCERTAIN_PARAMS = ("lam", "sigma_j", "sigma")


def log_param_se(x: np.ndarray, p: JumpHMMParams, state: int, names=UNCERTAIN_PARAMS, h: float = 0.05) -> dict:
    """Standard errors of log-parameters of one state from the observed information.

    Central finite differences of the log-likelihood in log-parameter space,
    taken jointly over `names` so trade-offs between them (a few large jumps
    versus many small ones) widen the errors as they should. Other parameters
    are held at their estimates, so these are lower bounds on the true
    uncertainty. Assumes p is a converged fit (gradient near zero).
    """
    x = _check_x(x)
    k = len(names)

    def ll_at(delta: np.ndarray) -> float:
        changes = {}
        for name, d in zip(names, delta, strict=True):
            arr = getattr(p, name).copy()
            arr[state] *= np.exp(d)
            changes[name] = arr
        return loglik(x, p.copy(**changes))

    f0 = ll_at(np.zeros(k))
    H = np.zeros((k, k))
    e = np.eye(k) * h
    for a in range(k):
        H[a, a] = (ll_at(e[a]) - 2 * f0 + ll_at(-e[a])) / h**2
        for b in range(a + 1, k):
            H[a, b] = H[b, a] = (
                ll_at(e[a] + e[b]) - ll_at(e[a] - e[b]) - ll_at(-e[a] + e[b]) + ll_at(-e[a] - e[b])
            ) / (4 * h**2)
    info = -H
    try:
        cov = np.linalg.inv(info)
        se = np.sqrt(np.where(np.diag(cov) > 0, np.diag(cov), np.inf))
    except np.linalg.LinAlgError:
        se = np.full(k, np.inf)
    return dict(zip(names, se.tolist(), strict=True))


def diagnostics(
    x: np.ndarray, result: FitResult, min_intervals: int = 200, max_log_se: float = 0.3, uncertainty: bool = True
) -> dict:
    """Separation and identifiability report for a fitted model.

    A state is flagged when it has too few expected intervals, or when the
    standard error of its log jump intensity exceeds `max_log_se` (about ±35%).
    """
    p = result.params
    gamma, _, _ = forward_backward(x, p)
    se = [log_param_se(x, p, i) for i in range(p.n_states)] if uncertainty else []
    weak = []
    for i in range(p.n_states):
        if result.occupancy[i] < min_intervals:
            weak.append(f"state {i}: only {result.occupancy[i]:.0f} expected intervals")
        if se and se[i]["lam"] > max_log_se:
            weak.append(
                f"state {i}: jump intensity weakly identified (s.e. of log lam {se[i]['lam']:.2f}, "
                f"{result.expected_jumps[i]:.0f} expected jumps)"
            )
    return {
        "log_se": se,
        "occupancy_share": (result.occupancy / result.occupancy.sum()).tolist(),
        "expected_jumps": result.expected_jumps.tolist(),
        "mean_dwell_s": p.mean_dwell_s().tolist(),
        "mean_max_posterior": float(gamma.max(axis=1).mean()),
        "overlap": state_overlap(p).tolist(),
        "jump_approximation": [jump_approximation_error(p, i) for i in range(p.n_states)],
        "weakly_identified": weak,
        "converged": result.converged,
        "monotone": result.monotone,
    }
