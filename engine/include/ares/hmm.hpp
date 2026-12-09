#pragma once
// Regime HMM recursions (README section 6): the time-step loops of
// strategy/ares/models/regime.py::forward_backward, which stays the reference
// implementation the tests compare against. Python keeps the emission model and
// the M-step; only the sequential part runs here.
//
// Inputs are scaled likelihoods, B[t][j] = L_j(x_t) / max_j L_j(x_t), so no row
// underflows; each step is normalised, so nothing underflows over time either.
// All matrices are row-major: A is K x K, B, alpha and beta are T x K.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace ares::hmm {

// Filtered probabilities alpha[t] = B[t] * pred[t] / c[t], pred[0] = pi0,
// pred[t+1] = alpha[t] A. The log-likelihood is sum log c[t] + sum log max_j L_j(x_t).
// Returns false at the first step no state can explain (c[t] = 0).
inline bool forward(std::size_t T, std::size_t K, const double* pi0, const double* A, const double* B, double* alpha,
                    double* c) {
    std::vector<double> pred(pi0, pi0 + K);
    for (std::size_t t = 0; t < T; ++t) {
        double* a = alpha + t * K;
        const double* b = B + t * K;
        double s = 0.0;
        for (std::size_t j = 0; j < K; ++j) {
            a[j] = pred[j] * b[j];
            s += a[j];
        }
        if (!(s > 0.0)) return false;
        c[t] = s;
        for (std::size_t j = 0; j < K; ++j) a[j] /= s;
        for (std::size_t j = 0; j < K; ++j) {
            double p = 0.0;
            for (std::size_t i = 0; i < K; ++i) p += a[i] * A[i * K + j];
            pred[j] = p;
        }
    }
    return true;
}

// beta[T-1] = 1, beta[t] = A (B[t+1] * beta[t+1]) / c[t+1], with c from forward().
inline void backward(std::size_t T, std::size_t K, const double* A, const double* B, const double* c, double* beta) {
    if (T == 0) return;
    for (std::size_t j = 0; j < K; ++j) beta[(T - 1) * K + j] = 1.0;
    std::vector<double> m(K);
    for (std::size_t t = T - 1; t-- > 0;) {
        const double* bn = B + (t + 1) * K;
        const double* betan = beta + (t + 1) * K;
        for (std::size_t j = 0; j < K; ++j) m[j] = bn[j] * betan[j];
        for (std::size_t i = 0; i < K; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < K; ++j) s += A[i * K + j] * m[j];
            beta[t * K + i] = s / c[t + 1];
        }
    }
}

// One causal filter step per grid interval, as the live loop runs it (and the backtest,
// through the same function, so both see the same probabilities bit for bit).
// Emission of state j: a mixture over jump counts c of N(mean_jc, var_jc) with weights
// exp(logw_jc) (strategy/ares/models/regime.py: jump_log_weights, component_moments).
// The step takes two consecutive grid microprices and works on x = 1e4 ln(m1 / m0), the
// return in bps. It also reports the prequential log-likelihood log p(x | past) (README
// section 15), the PIT value F(x | past), and the log-loss the model itself expects at
// this step, sum_j pred_j lbar_j (lbar from set_expected_loss), for the health monitors.
class OnlineFilter {
public:
    OnlineFilter(std::size_t K, std::size_t C, const double* A, const double* mean, const double* logw,
                 const double* var)
        : K_(K),
          C_(C),
          A_(A, A + K * K),
          mean_(mean, mean + K * C),
          w_(K * C),
          coef_(K * C),
          inv2v_(K * C),
          sd_(K * C),
          lbar_(K, 0.0),
          pi_(K, 0.0),
          pred_(K, 0.0),
          row_(K, 0.0),
          z_(K * C, 0.0) {
        constexpr double kLog2Pi = 1.8378770664093453;
        for (std::size_t i = 0; i < K * C; ++i) {
            w_[i] = std::exp(logw[i]);
            coef_[i] = logw[i] - 0.5 * (kLog2Pi + std::log(var[i]));
            inv2v_[i] = 0.5 / var[i];
            sd_[i] = std::sqrt(var[i]);
        }
        if (K > 0) pi_[0] = 1.0;
    }

    std::size_t states() const { return K_; }
    const double* pi() const { return pi_.data(); }

    // Expected log-loss per state (the CUSUM's reference).
    void set_expected_loss(const double* lbar) { std::copy(lbar, lbar + K_, lbar_.begin()); }

    // Start a new stretch at pi (no transition before the first step).
    void reset(const double* pi) {
        std::copy(pi, pi + K_, pi_.begin());
        started_ = false;
    }

    // out_pi[K] gets the posterior; stats[4] = {x bps, log p(x | past), PIT, expected
    // log-loss}. False if the
    // microprices cannot make a return (the posterior is then unchanged).
    bool step(double m0, double m1, double* out_pi, double* stats) {
        if (!(m0 > 0.0) || !(m1 > 0.0) || !std::isfinite(m0) || !std::isfinite(m1)) return false;
        const double x = 1e4 * std::log(m1 / m0);
        for (std::size_t j = 0; j < K_; ++j) {
            if (started_) {
                double p = 0.0;
                for (std::size_t i = 0; i < K_; ++i) p += pi_[i] * A_[i * K_ + j];
                pred_[j] = p;
            } else {
                pred_[j] = pi_[j];
            }
        }
        double zmax = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < K_ * C_; ++i) {
            const double d = x - mean_[i];
            z_[i] = coef_[i] - d * d * inv2v_[i];
            zmax = std::max(zmax, z_[i]);
        }
        double c = 0.0;
        for (std::size_t j = 0; j < K_; ++j) {
            double r = 0.0;
            for (std::size_t k = 0; k < C_; ++k) r += std::exp(z_[j * C_ + k] - zmax);
            row_[j] = r;
            c += pred_[j] * r;
        }
        double logpred;
        if (c > 0.0 && std::isfinite(c)) {
            for (std::size_t j = 0; j < K_; ++j) pi_[j] = pred_[j] * row_[j] / c;
            logpred = std::log(c) + zmax;
        } else {
            // Every state with weight explains x with zero probability after scaling: log space.
            double lmax = -std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < K_; ++j) {
                double lj = -std::numeric_limits<double>::infinity();
                for (std::size_t k = 0; k < C_; ++k) lj = std::max(lj, z_[j * C_ + k]);
                double r = 0.0;
                for (std::size_t k = 0; k < C_; ++k) r += std::exp(z_[j * C_ + k] - lj);
                row_[j] = std::log(std::max(pred_[j], 1e-300)) + lj + std::log(r);
                lmax = std::max(lmax, row_[j]);
            }
            double s = 0.0;
            for (std::size_t j = 0; j < K_; ++j) s += std::exp(row_[j] - lmax);
            for (std::size_t j = 0; j < K_; ++j) pi_[j] = std::exp(row_[j] - lmax) / s;
            logpred = lmax + std::log(s);
        }
        double u = 0.0, expected = 0.0;
        for (std::size_t j = 0; j < K_; ++j) expected += pred_[j] * lbar_[j];
        for (std::size_t j = 0; j < K_; ++j) {
            double f = 0.0;
            for (std::size_t k = 0; k < C_; ++k) {
                const std::size_t i = j * C_ + k;
                f += w_[i] * 0.5 * std::erfc(-(x - mean_[i]) / (sd_[i] * 1.4142135623730951));
            }
            u += pred_[j] * f;
        }
        started_ = true;
        std::copy(pi_.begin(), pi_.end(), out_pi);
        stats[0] = x;
        stats[1] = logpred;
        stats[2] = std::min(1.0, std::max(0.0, u));
        stats[3] = expected;
        return true;
    }

private:
    std::size_t K_, C_;
    std::vector<double> A_, mean_, w_, coef_, inv2v_, sd_, lbar_, pi_, pred_, row_, z_;
    bool started_ = false;
};

}  // namespace ares::hmm
