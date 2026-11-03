#pragma once
// Regime HMM recursions (README section 6): the time-step loops of
// strategy/ares/models/regime.py::forward_backward, which stays the reference
// implementation the tests compare against. Python keeps the emission model and
// the M-step; only the sequential part runs here.
//
// Inputs are scaled likelihoods, B[t][j] = L_j(x_t) / max_j L_j(x_t), so no row
// underflows; each step is normalised, so nothing underflows over time either.
// All matrices are row-major: A is K x K, B, alpha and beta are T x K.

#include <cstddef>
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

}  // namespace ares::hmm
