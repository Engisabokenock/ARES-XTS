"""Python reference of the regime-aware Avellaneda-Stoikov quote formula.

Mirrors engine/include/ares/quoting.hpp line for line; strategy/tests/test_equivalence.py
requires the two to agree to 1e-9. Change both together. There are no trading
defaults here: every number comes from config/ or the parameter file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

QUOTE_OK = 0
PULLED_LIQUIDATION = 1
INVENTORY_CAP_BID = 2
INVENTORY_CAP_ASK = 4
FEE_FLOOR = 8
BAD_INPUT = 16

MAX_REGIMES = 4  # K is 2 to 4 in a parameter file; state K-1 is the liquidation regime


@dataclass
class RegimeInputs:
    """Per-regime inputs for K = len(pi) regimes, sorted calmest first (state K-1 is liquidation)."""

    pi: list[float]
    sigma_bps: list[float]  # diffusive vol per regime, bps per sqrt(s)
    k: list[float]  # liquidity density per regime, 1/USDT
    alpha: float = 0.0  # direction skew in [-1, 1]


@dataclass
class QuoteConfig:
    gamma: float  # 1/USDT
    tau_s: float
    tick: float  # USDT
    lot: float  # BTC
    base_size: float  # BTC
    q_max: float  # BTC
    maker_fee: float  # rate per side
    pull_threshold: float  # pi(liquidation)
    c_entropy_spread: float = 0.0
    c_entropy_size: float = 0.0
    c_alpha: float = 0.0
    spread_multiplier: float = 1.0  # model-health ladder (amber)
    size_multiplier: float = 1.0


@dataclass
class MarketInputs:
    s: float  # microprice, USDT
    q: float = 0.0  # inventory, BTC
    sigma_live: float = 0.0  # USDT per sqrt(s)
    best_bid: float = 0.0  # USDT; 0 disables the post-only clamp
    best_ask: float = 0.0


@dataclass
class Quotes:
    bid_on: bool = False
    ask_on: bool = False
    bid: float = 0.0
    ask: float = 0.0
    bid_size: float = 0.0
    ask_size: float = 0.0
    reservation: float = 0.0
    total_spread: float = 0.0
    sigma: float = 0.0
    k_eff: float = 0.0
    entropy: float = 0.0
    reason: int = QUOTE_OK


def as_reservation(
    s_usdt: float, q_btc: float, gamma_per_usdt: float, sigma_usdt_per_sqrt_s: float, tau_s: float
) -> float:
    return s_usdt - q_btc * gamma_per_usdt * sigma_usdt_per_sqrt_s * sigma_usdt_per_sqrt_s * tau_s


def as_total_spread(gamma_per_usdt: float, sigma_usdt_per_sqrt_s: float, tau_s: float, k_per_usdt: float) -> float:
    """Total spread delta_a + delta_b, USDT."""
    return gamma_per_usdt * sigma_usdt_per_sqrt_s * sigma_usdt_per_sqrt_s * tau_s + (2.0 / gamma_per_usdt) * math.log1p(
        gamma_per_usdt / k_per_usdt
    )


def normalized_entropy(pi: list[float]) -> float:
    """H(pi) / ln K; 0 for a single regime."""
    if len(pi) < 2:
        return 0.0
    h = 0.0
    for p in pi:
        if p > 0.0:
            h -= p * math.log(p)
    return h / math.log(len(pi))


def _floor_to(x: float, step: float) -> float:
    return math.floor(x / step + 1e-9) * step


def _ceil_to(x: float, step: float) -> float:
    return math.ceil(x / step - 1e-9) * step


def compute_quotes(m: MarketInputs, reg: RegimeInputs, cfg: QuoteConfig) -> Quotes:
    out = Quotes()
    n = len(reg.pi)
    if (
        not (m.s > 0.0)
        or not (cfg.gamma > 0.0)
        or not (cfg.tick > 0.0)
        or not (cfg.lot > 0.0)
        or not (1 <= n <= MAX_REGIMES)
        or len(reg.sigma_bps) != n
        or len(reg.k) != n
    ):
        out.reason = BAD_INPUT
        return out

    var_eff = 0.0
    k_eff = 0.0
    for i in range(n):
        sig_usdt = reg.sigma_bps[i] * m.s * 1e-4
        var_eff += reg.pi[i] * sig_usdt * sig_usdt
        k_eff += reg.pi[i] * reg.k[i]
    if not (k_eff > 0.0):
        out.reason = BAD_INPUT
        return out
    sigma = max(math.sqrt(var_eff), m.sigma_live)
    h = normalized_entropy(reg.pi)
    out.sigma, out.k_eff, out.entropy = sigma, k_eff, h

    r = as_reservation(m.s, m.q, cfg.gamma, sigma, cfg.tau_s)
    a = min(max(reg.alpha, -1.0), 1.0)
    r += cfg.c_alpha * a * sigma * math.sqrt(cfg.tau_s)
    out.reservation = r
    out.total_spread = (
        as_total_spread(cfg.gamma, sigma, cfg.tau_s, k_eff) * (1.0 + cfg.c_entropy_spread * h) * cfg.spread_multiplier
    )

    if reg.pi[n - 1] > cfg.pull_threshold:
        out.reason = PULLED_LIQUIDATION
        return out

    half = max(0.5 * out.total_spread, cfg.tick)
    if 2.0 * half <= 2.0 * cfg.maker_fee * m.s:
        out.reason = FEE_FLOOR
        return out

    bid = _floor_to(r - half, cfg.tick)
    ask = _ceil_to(r + half, cfg.tick)
    if m.best_ask > 0.0:
        bid = min(bid, m.best_ask - cfg.tick)
    if m.best_bid > 0.0:
        ask = max(ask, m.best_bid + cfg.tick)
    out.bid, out.ask = bid, ask

    size = _floor_to(cfg.base_size * max(0.0, 1.0 - cfg.c_entropy_size * h) * cfg.size_multiplier, cfg.lot)
    out.bid_size = max(0.0, min(size, _floor_to(cfg.q_max - m.q, cfg.lot)))
    out.ask_size = max(0.0, min(size, _floor_to(cfg.q_max + m.q, cfg.lot)))
    out.bid_on = out.bid_size > 0.0 and bid > 0.0
    out.ask_on = out.ask_size > 0.0
    if m.q >= cfg.q_max:
        out.reason |= INVENTORY_CAP_BID
    if m.q <= -cfg.q_max:
        out.reason |= INVENTORY_CAP_ASK
    return out
