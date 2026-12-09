#pragma once
// Optimal unwinding (README section 9): Almgren–Chriss schedules for the kill
// switch and for inventory-cap breaches.
//
//   min over v_t of E[C] + lambda Var(C),  x(t) = X sinh(kappa (T - t)) / sinh(kappa T),
//   kappa = sqrt(lambda sigma^2 / eta)
//
// Units: X in BTC, sigma in USDT per sqrt(s) (price volatility), eta in
// USDT s / BTC^2 (temporary impact: trading at v BTC/s costs eta v USDT per BTC),
// lambda in 1/USDT. kappa -> 0 gives the straight line X (1 - t/T) (TWAP).
//
// The schedule only says how much inventory should be left at each moment; the
// engine sends whatever lies between the inventory it knows (from fill reports)
// and the schedule's target, so a slice that was not sent, partly filled or
// filled late is caught up at the next decision. Rules on top of the schedule:
//   fits the touch   if the whole amount fits the opposite best level, it goes in
//                    one order (T = 0): nothing is gained by waiting
//   participation    a slice never takes more than max_touch_participation of
//                    the visible depth on the opposite side (depth_levels levels),
//                    so the unwind cannot become a cascade
//   lot              slices are whole lots; the last part below one lot is left
// Every slice still passes through the quote manager (one market order in
// flight at a time) and reduces |q|, which the risk manager always allows.
// Python reference: strategy/ares/execution/almgren_chriss.py.

#include <algorithm>
#include <cmath>

namespace ares {

struct UnwindConfig {
    double horizon_s = 0.0;                // T; 0 = one market order for the whole amount
    double risk_aversion_per_usdt = 0.0;   // lambda
    double impact_eta = 0.0;               // eta, USDT s / BTC^2
    double max_touch_participation = 1.0;  // fraction of the visible opposite depth per slice
    int depth_levels = 5;                  // levels counted as visible depth
};

// kappa = sqrt(lambda sigma^2 / eta); 0 when any input is not positive (TWAP).
inline double ac_kappa(double risk_aversion_per_usdt, double sigma_usdt_per_sqrt_s, double impact_eta) {
    if (!(risk_aversion_per_usdt > 0.0) || !(sigma_usdt_per_sqrt_s > 0.0) || !(impact_eta > 0.0)) return 0.0;
    return std::sqrt(risk_aversion_per_usdt * sigma_usdt_per_sqrt_s * sigma_usdt_per_sqrt_s / impact_eta);
}

// Fraction of the starting inventory still held at t (1 at t = 0, 0 at t >= T).
inline double ac_fraction(double t_s, double horizon_s, double kappa) {
    if (!(horizon_s > 0.0) || t_s >= horizon_s) return 0.0;
    if (t_s <= 0.0) return 1.0;
    const double kT = kappa * horizon_s;
    if (!(kT > 1e-8)) return 1.0 - t_s / horizon_s;  // the kappa -> 0 limit
    if (kT > 700.0) return std::exp(-kappa * t_s);   // sinh ratio without overflow
    return std::sinh(kappa * (horizon_s - t_s)) / std::sinh(kT);
}

// Holdings x(t) for a starting inventory X (any sign).
inline double ac_holding(double x0, double t_s, double horizon_s, double kappa) {
    return x0 * ac_fraction(t_s, horizon_s, kappa);
}

// One unwind in progress: from |q0| down to `floor` (0 for the kill switch, q_max
// for a cap breach) along the Almgren–Chriss path.
class Unwinder {
public:
    explicit Unwinder(UnwindConfig cfg = {}) : cfg_(cfg) {}
    void set_config(const UnwindConfig& cfg) { cfg_ = cfg; }
    const UnwindConfig& config() const { return cfg_; }

    bool active() const { return active_; }
    void stop() { active_ = false; }

    // fits_touch: the whole excess fits the opposite best level (send it at once).
    void start(double now_s, double abs_q, double floor_btc, double sigma_usdt_per_sqrt_s, bool fits_touch) {
        active_ = true;
        t0_ = now_s;
        excess0_ = std::max(0.0, abs_q - floor_btc);
        floor_ = floor_btc;
        horizon_ = fits_touch ? 0.0 : cfg_.horizon_s;
        kappa_ = ac_kappa(cfg_.risk_aversion_per_usdt, sigma_usdt_per_sqrt_s, cfg_.impact_eta);
    }

    // |q| the schedule wants at now_s.
    double target_abs(double now_s) const {
        if (!active_) return 0.0;
        return floor_ + excess0_ * ac_fraction(now_s - t0_, horizon_, kappa_);
    }

    // Size of the slice to send now (whole lots, 0 = nothing): what lies between the
    // known |q| and the schedule, capped by the participation rule.
    double slice(double now_s, double abs_q, double opposite_depth_btc, double lot_btc) const {
        if (!active_ || !(lot_btc > 0.0)) return 0.0;
        double want = abs_q - target_abs(now_s);
        const double cap = cfg_.max_touch_participation * opposite_depth_btc;
        if (horizon_ > 0.0) want = std::min(want, cap);  // a single order that fits the touch is not capped
        want = std::min(want, abs_q - floor_);
        if (!(want > 0.0)) return 0.0;
        return std::floor(want / lot_btc + 1e-9) * lot_btc;
    }

    double kappa() const { return kappa_; }
    double horizon_s() const { return horizon_; }
    double floor_btc() const { return floor_; }

private:
    UnwindConfig cfg_;
    bool active_ = false;
    double t0_ = 0.0;
    double excess0_ = 0.0;
    double floor_ = 0.0;
    double horizon_ = 0.0;
    double kappa_ = 0.0;
};

}  // namespace ares
