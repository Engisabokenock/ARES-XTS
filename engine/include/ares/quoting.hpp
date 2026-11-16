#pragma once
// Regime-aware Avellaneda-Stoikov quoting (README section 7).
//
//   r            = s - q * gamma * sigma^2 * tau
//   delta_a + b  = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)
//
// sigma^2 and k are blended across the K regimes (2 to 4, from the parameter
// file) with the HMM probabilities pi. States are sorted by volatility: state
// K-1 is the liquidation regime the pull threshold applies to.
// strategy/ares/control/avellaneda.py is the Python reference of this file;
// the two must agree to 1e-9 (strategy/tests/test_equivalence.py).
//
// Every number that matters (fees, limits, thresholds) comes from config or
// the parameter file; the structs below have no trading defaults.

#include <algorithm>
#include <cmath>

namespace ares {

constexpr int kMaxRegimes = 4;

struct RegimeInputs {
    int n = 3;  // K, number of regimes in use (1 to kMaxRegimes)
    double pi[kMaxRegimes] = {1.0, 0.0, 0.0, 0.0};
    double sigma_bps[kMaxRegimes] = {0.0, 0.0, 0.0, 0.0};  // diffusive vol per regime, bps per sqrt(s)
    double k[kMaxRegimes] = {0.0, 0.0, 0.0, 0.0};          // liquidity density per regime, 1/USDT
    double alpha = 0.0;                                    // direction skew in [-1, 1]
};

struct QuoteConfig {
    double gamma = 0.0;              // risk aversion, 1/USDT
    double tau_s = 0.0;              // rolling horizon T - t, seconds
    double tick = 0.0;               // price tick, USDT
    double lot = 0.0;                // quantity step, BTC
    double base_size = 0.0;          // quote size before entropy shrink, BTC
    double q_max = 0.0;              // inventory cap, BTC
    double maker_fee = 0.0;          // maker fee rate per side
    double pull_threshold = 0.0;     // pull both quotes above this pi(liquidation)
    double c_entropy_spread = 0.0;   // spread * (1 + c * H)
    double c_entropy_size = 0.0;     // size * (1 - c * H)
    double c_alpha = 0.0;            // r' = r + c * alpha * sigma * sqrt(tau)
    double spread_multiplier = 1.0;  // model-health ladder: amber widens the spread
    double size_multiplier = 1.0;    // model-health ladder: amber shrinks the size
};

struct MarketInputs {
    double s = 0.0;           // microprice, USDT
    double q = 0.0;           // net inventory, BTC
    double sigma_live = 0.0;  // live EWMA volatility, USDT per sqrt(s)
    double best_bid = 0.0;    // USDT, for the post-only clamp; 0 disables it
    double best_ask = 0.0;    // USDT
};

enum QuoteReason : int {
    kQuoteOk = 0,
    kPulledLiquidation = 1,
    kInventoryCapBid = 2,
    kInventoryCapAsk = 4,
    kFeeFloor = 8,
    kBadInput = 16,
};

struct Quotes {
    bool bid_on = false;
    bool ask_on = false;
    double bid = 0.0;           // USDT
    double ask = 0.0;           // USDT
    double bid_size = 0.0;      // BTC
    double ask_size = 0.0;      // BTC
    double reservation = 0.0;   // USDT
    double total_spread = 0.0;  // USDT, after the entropy and health multipliers, before ticks
    double sigma = 0.0;         // volatility actually used, USDT per sqrt(s)
    double k_eff = 0.0;         // 1/USDT
    double entropy = 0.0;       // normalised regime entropy in [0, 1]
    int reason = kQuoteOk;
};

inline double as_reservation(double s_usdt, double q_btc, double gamma_per_usdt, double sigma_usdt_per_sqrt_s,
                             double tau_s) {
    return s_usdt - q_btc * gamma_per_usdt * sigma_usdt_per_sqrt_s * sigma_usdt_per_sqrt_s * tau_s;
}

// Total spread delta_a + delta_b in USDT.
inline double as_total_spread(double gamma_per_usdt, double sigma_usdt_per_sqrt_s, double tau_s, double k_per_usdt) {
    return gamma_per_usdt * sigma_usdt_per_sqrt_s * sigma_usdt_per_sqrt_s * tau_s +
           (2.0 / gamma_per_usdt) * std::log1p(gamma_per_usdt / k_per_usdt);
}

// H(pi) / ln(K): 0 when one regime is certain, 1 when all K are equally likely.
inline double normalized_entropy(const double* pi, int n) {
    if (n < 2) return 0.0;
    double h = 0.0;
    for (int i = 0; i < n; ++i) {
        if (pi[i] > 0.0) h -= pi[i] * std::log(pi[i]);
    }
    return h / std::log(static_cast<double>(n));
}

inline double floor_to(double x, double step) { return std::floor(x / step + 1e-9) * step; }
inline double ceil_to(double x, double step) { return std::ceil(x / step - 1e-9) * step; }

inline Quotes compute_quotes(const MarketInputs& m, const RegimeInputs& reg, const QuoteConfig& cfg) {
    Quotes out;
    if (!(m.s > 0.0) || !(cfg.gamma > 0.0) || !(cfg.tick > 0.0) || !(cfg.lot > 0.0) || reg.n < 1 ||
        reg.n > kMaxRegimes) {
        out.reason = kBadInput;
        return out;
    }

    // Regime blending: variances and k mix linearly in pi.
    double var_eff = 0.0, k_eff = 0.0;
    for (int i = 0; i < reg.n; ++i) {
        const double sig_usdt = reg.sigma_bps[i] * m.s * 1e-4;
        var_eff += reg.pi[i] * sig_usdt * sig_usdt;
        k_eff += reg.pi[i] * reg.k[i];
    }
    if (!(k_eff > 0.0)) {
        out.reason = kBadInput;
        return out;
    }
    // A sudden spike is not hidden by a calm regime label: use the larger.
    const double sigma = std::max(std::sqrt(var_eff), m.sigma_live);
    const double h = normalized_entropy(reg.pi, reg.n);
    out.sigma = sigma;
    out.k_eff = k_eff;
    out.entropy = h;

    double r = as_reservation(m.s, m.q, cfg.gamma, sigma, cfg.tau_s);
    const double a = std::clamp(reg.alpha, -1.0, 1.0);
    r += cfg.c_alpha * a * sigma * std::sqrt(cfg.tau_s);
    out.reservation = r;
    out.total_spread =
        as_total_spread(cfg.gamma, sigma, cfg.tau_s, k_eff) * (1.0 + cfg.c_entropy_spread * h) * cfg.spread_multiplier;

    if (reg.pi[reg.n - 1] > cfg.pull_threshold) {
        out.reason = kPulledLiquidation;
        return out;
    }

    const double half = std::max(0.5 * out.total_spread, cfg.tick);
    if (2.0 * half <= 2.0 * cfg.maker_fee * m.s) {
        out.reason = kFeeFloor;
        return out;
    }

    // Round away from r so rounding never narrows the spread.
    double bid = floor_to(r - half, cfg.tick);
    double ask = ceil_to(r + half, cfg.tick);
    // Post-only: never cross the opposite touch.
    if (m.best_ask > 0.0) bid = std::min(bid, m.best_ask - cfg.tick);
    if (m.best_bid > 0.0) ask = std::max(ask, m.best_bid + cfg.tick);
    out.bid = bid;
    out.ask = ask;

    const double size =
        floor_to(cfg.base_size * std::max(0.0, 1.0 - cfg.c_entropy_size * h) * cfg.size_multiplier, cfg.lot);
    // The inventory cap is enforced on the size, so a fill can never breach it.
    out.bid_size = std::max(0.0, std::min(size, floor_to(cfg.q_max - m.q, cfg.lot)));
    out.ask_size = std::max(0.0, std::min(size, floor_to(cfg.q_max + m.q, cfg.lot)));
    out.bid_on = out.bid_size > 0.0 && bid > 0.0;
    out.ask_on = out.ask_size > 0.0;
    if (m.q >= cfg.q_max) out.reason |= kInventoryCapBid;
    if (m.q <= -cfg.q_max) out.reason |= kInventoryCapAsk;
    return out;
}

}  // namespace ares
