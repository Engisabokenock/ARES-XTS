#pragma once
// Online multivariate Hawkes intensities with exponential kernels and a decay
// shared per row (README section 6):
//
//   lambda_i(t) = mu_i + sum_j alpha_ij * sum_{u < t, type j} exp(-beta_i (t - u))
//
// O(D) per event: decay every row since the last event, then add alpha[:, k].
// Parameters come from strategy/ares/models/hawkes.py.

#include <array>
#include <cmath>
#include <cstddef>

namespace ares {

enum HawkesEvent : int { kMarketBuy = 0, kMarketSell = 1, kBidCancel = 2, kAskCancel = 3 };

template <std::size_t D>
class HawkesIntensity {
public:
    std::array<double, D> mu{};
    std::array<std::array<double, D>, D> alpha{};  // alpha[i][j]: excitation of type i by one type-j event
    std::array<double, D> beta{};                  // decay per row i

    void reset(double t0 = 0.0) {
        excite_.fill(0.0);
        last_t_ = t0;
    }

    void advance(double t) {
        const double dt = t - last_t_;
        if (dt <= 0.0) return;
        for (std::size_t i = 0; i < D; ++i) excite_[i] *= std::exp(-beta[i] * dt);
        last_t_ = t;
    }

    void on_event(double t, std::size_t type) {
        advance(t);
        for (std::size_t i = 0; i < D; ++i) excite_[i] += alpha[i][type];
    }

    // Intensity at the time of the last advance/event.
    double intensity(std::size_t i) const { return mu[i] + excite_[i]; }

    double intensity_at(std::size_t i, double t) const {
        const double dt = t > last_t_ ? t - last_t_ : 0.0;
        return mu[i] + excite_[i] * std::exp(-beta[i] * dt);
    }

    double last_time() const { return last_t_; }

private:
    std::array<double, D> excite_{};
    double last_t_ = 0.0;
};

using Hawkes4 = HawkesIntensity<4>;

// Sell pressure relative to its background: (lambda_sell + lambda_bidcancel) / (mu_sell + mu_bidcancel).
inline double sell_toxicity(const Hawkes4& h) {
    return (h.intensity(kMarketSell) + h.intensity(kBidCancel)) / (h.mu[kMarketSell] + h.mu[kBidCancel]);
}

inline double buy_toxicity(const Hawkes4& h) {
    return (h.intensity(kMarketBuy) + h.intensity(kAskCancel)) / (h.mu[kMarketBuy] + h.mu[kAskCancel]);
}

}  // namespace ares
