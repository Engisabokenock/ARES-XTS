#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

// ---------------------------------------------------------------- the online (live) filter

namespace {
// Two regimes, one Gaussian each (bps returns): calm sd 1, volatile sd 5.
constexpr std::size_t kK = 2;
const double kA[] = {0.95, 0.05, 0.10, 0.90};
const double kMean[] = {0.0, 0.0};
const double kLogw[] = {0.0, 0.0};
const double kVar[] = {1.0, 25.0};

double normal_pdf(double x, double m, double v) {
    return std::exp(-0.5 * (x - m) * (x - m) / v) / std::sqrt(2.0 * 3.141592653589793 * v);
}
}  // namespace

TEST(hmm_online_filter_matches_the_forward_recursion) {
    ares::hmm::OnlineFilter f(kK, 1, kA, kMean, kLogw, kVar);
    const double pi0[] = {0.7, 0.3};
    f.reset(pi0);
    const double xs[] = {0.3, -0.8, 6.0, -9.0, 4.5, 0.1, 0.0, -0.2, 0.4, 12.0};
    std::vector<double> pred(pi0, pi0 + kK), post(kK);
    double m0 = 67000.0;
    for (std::size_t t = 0; t < sizeof(xs) / sizeof(xs[0]); ++t) {
        const double m1 = m0 * std::exp(xs[t] / 1e4);
        double out[kK] = {}, stats[4] = {};
        CHECK(f.step(m0, m1, out, stats));
        // By hand: predict (no transition on the first step after reset), weigh, normalise.
        if (t > 0) {
            for (std::size_t j = 0; j < kK; ++j) {
                pred[j] = 0.0;
                for (std::size_t i = 0; i < kK; ++i) pred[j] += post[i] * kA[i * kK + j];
            }
        }
        double c = 0.0, u = 0.0;
        for (std::size_t j = 0; j < kK; ++j) {
            post[j] = pred[j] * normal_pdf(stats[0], kMean[j], kVar[j]);
            c += post[j];
            u += pred[j] * 0.5 * std::erfc(-(stats[0] - kMean[j]) / std::sqrt(2.0 * kVar[j]));
        }
        for (std::size_t j = 0; j < kK; ++j) post[j] /= c;
        CHECK(std::fabs(stats[0] - xs[t]) < 1e-9);  // the return in bps
        for (std::size_t j = 0; j < kK; ++j) CHECK(std::fabs(out[j] - post[j]) < 1e-12);
        CHECK(std::fabs(stats[1] - std::log(c)) < 1e-10);  // log p(x | past)
        CHECK(std::fabs(stats[2] - u) < 1e-12);            // PIT under the predictive mixture
        CHECK(std::fabs(f.pi()[0] + f.pi()[1] - 1.0) < 1e-12);
        m0 = m1;
    }
    CHECK(f.pi()[1] > 0.9);  // the last 12 bps move belongs to the volatile regime
}

TEST(hmm_online_filter_expected_loss_and_bad_prices) {
    ares::hmm::OnlineFilter f(kK, 1, kA, kMean, kLogw, kVar);
    const double lbar[] = {1.4, 3.0};
    f.set_expected_loss(lbar);
    const double pi0[] = {0.25, 0.75};
    f.reset(pi0);
    double out[kK] = {-1.0, -1.0}, stats[4] = {0, 0, 0, 0};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(!f.step(0.0, 67000.0, out, stats));
    CHECK(!f.step(67000.0, -1.0, out, stats));
    CHECK(!f.step(nan, 67000.0, out, stats));
    CHECK(!f.step(67000.0, std::numeric_limits<double>::infinity(), out, stats));
    CHECK(out[0] == -1.0 && f.pi()[0] == 0.25 && f.pi()[1] == 0.75);  // untouched
    CHECK(f.step(67000.0, 67000.0, out, stats));
    CHECK(std::fabs(stats[3] - (0.25 * 1.4 + 0.75 * 3.0)) < 1e-12);  // first step: no transition
    CHECK(std::fabs(stats[2] - 0.5) < 1e-12);                        // a zero return is the median
}

TEST(hmm_online_filter_survives_returns_far_in_the_tails) {
    // A 2,000 bps jump underflows every density in linear space: the log-space branch keeps the
    // posterior finite, normalised, and on the wider regime.
    ares::hmm::OnlineFilter f(kK, 1, kA, kMean, kLogw, kVar);
    const double pi0[] = {0.999, 0.001};
    f.reset(pi0);
    double out[kK] = {}, stats[4] = {};
    CHECK(f.step(67000.0, 67000.0 * std::exp(0.2), out, stats));
    CHECK(std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(stats[1]));
    CHECK(std::fabs(out[0] + out[1] - 1.0) < 1e-12);
    CHECK(out[1] > 1.0 - 1e-9);
    const double expect = std::log(0.001 * normal_pdf(0.0, 0.0, 25.0)) - 0.5 * 2000.0 * 2000.0 / 25.0;
    CHECK(std::fabs(stats[1] - expect) < 1e-6 * std::fabs(expect));
    CHECK(stats[2] == 1.0);
}
