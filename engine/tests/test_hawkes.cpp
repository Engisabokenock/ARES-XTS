#include <cmath>
#include <utility>
#include <vector>

#include "ares/hawkes.hpp"
#include "harness.hpp"

TEST(hawkes_recursive_intensity_matches_direct_sum) {
    ares::Hawkes4 h;
    h.mu = {0.5, 0.6, 0.7, 0.8};
    for (std::size_t i = 0; i < 4; ++i) {
        h.beta[i] = 1.0 + 0.5 * static_cast<double>(i);
        for (std::size_t j = 0; j < 4; ++j)
            h.alpha[i][j] = 0.1 * static_cast<double>(i + 1) + 0.05 * static_cast<double>(j);
    }
    h.reset();
    const std::vector<std::pair<double, int>> ev = {{0.1, 1}, {0.4, 2}, {0.45, 1}, {1.2, 0}, {2.0, 3}};
    for (const auto& e : ev) h.on_event(e.first, static_cast<std::size_t>(e.second));
    const double t = 2.7;
    for (std::size_t i = 0; i < 4; ++i) {
        double direct = h.mu[i];
        for (const auto& e : ev)
            direct += h.alpha[i][static_cast<std::size_t>(e.second)] * std::exp(-h.beta[i] * (t - e.first));
        CHECK_NEAR(h.intensity_at(i, t), direct, 1e-12);
    }
}

TEST(hawkes_toxicity_rises_with_sell_burst) {
    ares::Hawkes4 h;
    h.mu = {1.0, 1.0, 1.0, 1.0};
    for (auto& row : h.alpha) row.fill(0.3);
    h.beta.fill(2.0);
    h.reset();
    CHECK_NEAR(ares::sell_toxicity(h), 1.0, 1e-12);
    for (int i = 0; i < 10; ++i) h.on_event(0.01 * i, ares::kMarketSell);
    CHECK(ares::sell_toxicity(h) > 2.0);
    h.advance(100.0);
    CHECK_NEAR(ares::sell_toxicity(h), 1.0, 1e-9);
}
