"""Almgren–Chriss optimal unwinding (README section 9): the Python reference of
engine/include/ares/unwind.hpp, used by the kill switch, inventory-cap breaches and
health red.

    minimise  E[C] + lambda Var(C)   over the holdings path x(t), x(0) = X, x(T) = 0
    E[C]    = eta * integral v(t)^2 dt          (temporary impact; v = -dx/dt, BTC/s)
    Var(C)  = sigma^2 * integral x(t)^2 dt      (price risk of what is still held)
    x*(t)   = X sinh(kappa (T - t)) / sinh(kappa T),   kappa = sqrt(lambda sigma^2 / eta)

Units: X in BTC, sigma in USDT per sqrt(s), eta in USDT s / BTC^2, lambda in 1/USDT.
kappa -> 0 (risk-neutral) gives the straight line X (1 - t/T). Discrete versions
below evaluate cost and variance of any schedule on a grid, so tests can check the
closed form is the minimiser and that the C++ schedule is the same function.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt


def kappa(risk_aversion_per_usdt: float, sigma_usdt_per_sqrt_s: float, impact_eta: float) -> float:
    if risk_aversion_per_usdt <= 0 or sigma_usdt_per_sqrt_s <= 0 or impact_eta <= 0:
        return 0.0
    return math.sqrt(risk_aversion_per_usdt * sigma_usdt_per_sqrt_s**2 / impact_eta)


def fraction(t_s: float, horizon_s: float, k: float) -> float:
    """Share of the starting inventory still held at t (the C++ ac_fraction)."""
    if horizon_s <= 0 or t_s >= horizon_s:
        return 0.0
    if t_s <= 0:
        return 1.0
    kt = k * horizon_s
    if kt <= 1e-8:
        return 1.0 - t_s / horizon_s
    if kt > 700.0:
        return math.exp(-k * t_s)
    return math.sinh(k * (horizon_s - t_s)) / math.sinh(kt)


def trajectory(x0: float, horizon_s: float, k: float, n: int) -> npt.NDArray[np.float64]:
    """Holdings at t_j = j T / n, j = 0..n."""
    t = np.linspace(0.0, horizon_s, n + 1)
    return np.array([x0 * fraction(float(ti), horizon_s, k) for ti in t])


def expected_cost(x: npt.ArrayLike, tau_s: float, impact_eta: float) -> float:
    """eta * sum v_j^2 tau, with v_j = (x_{j-1} - x_j) / tau (temporary impact of a discrete schedule)."""
    xx = np.asarray(x, dtype=float)
    v = -np.diff(xx) / tau_s
    return float(impact_eta * np.sum(v * v) * tau_s)


def variance(x: npt.ArrayLike, tau_s: float, sigma_usdt_per_sqrt_s: float) -> float:
    """sigma^2 * sum x_j^2 tau over the intervals (holdings at the start of each interval held for tau)."""
    xx = np.asarray(x, dtype=float)
    return float(sigma_usdt_per_sqrt_s**2 * np.sum(xx[:-1] ** 2) * tau_s)


def objective(x: npt.ArrayLike, tau_s: float, impact_eta: float, sigma: float, risk_aversion: float) -> float:
    return expected_cost(x, tau_s, impact_eta) + risk_aversion * variance(x, tau_s, sigma)


def discrete_optimum(
    x0: float, horizon_s: float, n: int, impact_eta: float, sigma: float, risk_aversion: float
) -> npt.NDArray[np.float64]:
    """The exact minimiser of the discrete objective (Almgren–Chriss 2001, section 3):
    x_j = X sinh(kt (T - t_j)) / sinh(kt T), with cosh(kt tau) = 1 + kappa^2 tau^2 / 2."""
    tau = horizon_s / n
    k = kappa(risk_aversion, sigma, impact_eta)
    kt = math.acosh(1.0 + 0.5 * (k * tau) ** 2) / tau if k > 0 else 0.0
    return trajectory(x0, horizon_s, kt, n)


def slices(x0: float, horizon_s: float, k: float, n: int, lot: float) -> npt.NDArray[np.float64]:
    """Order sizes on an n-step grid, in whole lots; whatever rounding leaves goes in the last."""
    x = trajectory(abs(x0), horizon_s, k, n)
    target = np.floor(x / lot + 1e-9) * lot
    sizes = -np.diff(target)
    sizes[-1] += target[-1]
    return np.maximum(sizes, 0.0)
