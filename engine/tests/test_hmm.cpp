#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "ares/capi.h"
#include "ares/hmm.hpp"
#include "harness.hpp"

TEST(hmm_two_steps_by_hand) {
    const double pi0[] = {0.5, 0.5};
    const double A[] = {0.9, 0.1, 0.2, 0.8};
    const double B[] = {1.0, 0.5, 0.25, 1.0};
    double alpha[4], c[2], beta[4];
    CHECK(ares::hmm::forward(2, 2, pi0, A, B, alpha, c));
    // t=0: (0.5, 0.25) / 0.75. pred = alpha0 A = (2/3, 1/3); t=1: (1/6, 1/3) / 0.5.
    CHECK_NEAR(c[0], 0.75, 1e-15);
    CHECK_NEAR(alpha[0], 2.0 / 3.0, 1e-15);
    CHECK_NEAR(c[1], 0.5, 1e-15);
    CHECK_NEAR(alpha[2], 1.0 / 3.0, 1e-15);
    CHECK_NEAR(alpha[3], 2.0 / 3.0, 1e-15);
    ares::hmm::backward(2, 2, A, B, c, beta);
    // beta0 = A (B1 * beta1) / c1 = (0.325, 0.85) / 0.5.
    CHECK_NEAR(beta[0], 0.65, 1e-15);
    CHECK_NEAR(beta[1], 1.7, 1e-15);
    CHECK_NEAR(beta[2], 1.0, 0);
}

TEST(hmm_scaled_alpha_beta_sum_to_one_every_step) {
    // With per-step normalisers, sum_j alpha[t][j] beta[t][j] = 1 for every t.
    const std::size_t T = 500, K = 3;
    const double pi0[] = {0.2, 0.5, 0.3};
    const double A[] = {0.97, 0.02, 0.01, 0.05, 0.9, 0.05, 0.1, 0.1, 0.8};
    std::vector<double> B(T * K), alpha(T * K), beta(T * K), c(T);
    std::uint32_t s = 12345;
    for (auto& b : B) {
        s = s * 1664525U + 1013904223U;
        b = 0.01 + (s >> 8) / 16777216.0;
    }
    CHECK(ares::hmm::forward(T, K, pi0, A, B.data(), alpha.data(), c.data()));
    ares::hmm::backward(T, K, A, B.data(), c.data(), beta.data());
    double worst = 0.0;
    for (std::size_t t = 0; t < T; ++t) {
        double g = 0.0;
        for (std::size_t j = 0; j < K; ++j) g += alpha[t * K + j] * beta[t * K + j];
        worst = std::max(worst, std::fabs(g - 1.0));
    }
    CHECK(worst < 1e-12);
}

TEST(hmm_c_api_rejects_bad_input) {
    const double pi0[] = {1.0, 0.0};
    const double A[] = {1.0, 0.0, 0.0, 1.0};
    const double B[] = {0.0, 1.0};  // only state 1 can explain x_0, but pi0 rules it out
    double alpha[2], c[1], beta[2];
    CHECK(ares_hmm_forward(1, 2, pi0, A, B, alpha, c) == ARES_ERR_VALIDATION);
    CHECK(ares_hmm_forward(0, 2, pi0, A, B, alpha, c) == ARES_ERR_VALIDATION);
    CHECK(ares_hmm_forward(1, 2, nullptr, A, B, alpha, c) == ARES_ERR_NULL);
    CHECK(ares_hmm_backward(1, 0, A, B, c, beta) == ARES_ERR_VALIDATION);
}
