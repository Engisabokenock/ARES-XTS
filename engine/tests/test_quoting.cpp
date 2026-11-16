#include <cmath>

#include "ares/quoting.hpp"
#include "harness.hpp"

namespace {

// Test fixtures carry explicit numbers; production numbers come from config/.
ares::QuoteConfig base_cfg() {
    ares::QuoteConfig c;
    c.gamma = 0.05;
    c.tau_s = 60.0;
    c.tick = 0.01;
    c.lot = 0.00001;
    c.base_size = 0.001;
    c.q_max = 0.01;
    c.maker_fee = 0.0;
    c.pull_threshold = 0.6;
    return c;
}

ares::RegimeInputs calm_regime() {
    ares::RegimeInputs r;
    r.pi[0] = 1.0;
    r.pi[1] = r.pi[2] = 0.0;
    r.sigma_bps[0] = 1.0;
    r.sigma_bps[1] = 3.0;
    r.sigma_bps[2] = 10.0;
    r.k[0] = 2.0;
    r.k[1] = 1.0;
    r.k[2] = 0.5;
    return r;
}

}  // namespace

TEST(as_closed_form_exact) {
    const double s = 50000.0, q = 0.004, g = 0.05, tau = 60.0, k = 2.0;
    const double sigma = 1.0 * s * 1e-4;  // 5 USDT / sqrt(s)
    CHECK_NEAR(ares::as_reservation(s, q, g, sigma, tau), s - q * g * sigma * sigma * tau, 0);
    CHECK_NEAR(ares::as_total_spread(g, sigma, tau, k), g * sigma * sigma * tau + (2.0 / g) * std::log(1.0 + g / k),
               1e-12);
    ares::MarketInputs m{s, q, 0.0, 0.0, 0.0};
    const auto qt = ares::compute_quotes(m, calm_regime(), base_cfg());
    CHECK(qt.reason == ares::kQuoteOk);
    CHECK_NEAR(qt.sigma, sigma, 1e-12);
    CHECK_NEAR(qt.reservation, ares::as_reservation(s, q, g, sigma, tau), 1e-9);
    CHECK_NEAR(qt.total_spread, ares::as_total_spread(g, sigma, tau, k), 1e-9);
    // Rounded away from r: never narrower than the formula.
    CHECK(qt.bid <= qt.reservation - qt.total_spread / 2 + 1e-9);
    CHECK(qt.ask >= qt.reservation + qt.total_spread / 2 - 1e-9);
    CHECK(qt.ask - qt.bid < qt.total_spread + 2 * 0.01 + 1e-9);
}

TEST(regime_blending) {
    auto r = calm_regime();
    r.pi[0] = 0.5;
    r.pi[1] = 0.3;
    r.pi[2] = 0.2;
    const double s = 40000.0;
    ares::QuoteConfig c = base_cfg();
    c.pull_threshold = 0.9;
    const auto qt = ares::compute_quotes({s, 0.0, 0.0, 0.0, 0.0}, r, c);
    double var = 0.0;
    for (int i = 0; i < 3; ++i) var += r.pi[i] * std::pow(r.sigma_bps[i] * s * 1e-4, 2);
    CHECK_NEAR(qt.sigma, std::sqrt(var), 1e-9);
    CHECK_NEAR(qt.k_eff, 0.5 * 2.0 + 0.3 * 1.0 + 0.2 * 0.5, 1e-12);
    const auto hot = ares::compute_quotes({s, 0.0, 100.0, 0.0, 0.0}, r, c);
    CHECK_NEAR(hot.sigma, 100.0, 0);
}

TEST(long_inventory_lowers_both_quotes) {
    const auto flat = ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, calm_regime(), base_cfg());
    const auto lng = ares::compute_quotes({50000.0, 0.008, 0.0, 0.0, 0.0}, calm_regime(), base_cfg());
    CHECK(lng.bid < flat.bid);
    CHECK(lng.ask < flat.ask);
    CHECK(lng.reservation < flat.reservation);
}

TEST(liquidation_regime_pulls) {
    auto r = calm_regime();
    r.pi[0] = 0.2;
    r.pi[1] = 0.1;
    r.pi[2] = 0.7;
    const auto qt = ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, r, base_cfg());
    CHECK(qt.reason == ares::kPulledLiquidation);
    CHECK(!qt.bid_on && !qt.ask_on);
}

TEST(inventory_cap_stops_growing_side) {
    const auto cfg = base_cfg();
    const auto at_cap = ares::compute_quotes({50000.0, 0.01, 0.0, 0.0, 0.0}, calm_regime(), cfg);
    CHECK(!at_cap.bid_on);
    CHECK(at_cap.ask_on);
    CHECK(at_cap.reason & ares::kInventoryCapBid);
    const auto near = ares::compute_quotes({50000.0, 0.0095, 0.0, 0.0, 0.0}, calm_regime(), cfg);
    CHECK_NEAR(near.bid_size, 0.0005, 1e-12);
    const auto short_cap = ares::compute_quotes({50000.0, -0.01, 0.0, 0.0, 0.0}, calm_regime(), cfg);
    CHECK(short_cap.bid_on && !short_cap.ask_on);
}

TEST(fee_floor_and_min_tick) {
    auto cfg = base_cfg();
    cfg.maker_fee = 0.01;  // 1%: spread must exceed 1000 USDT at s = 50000
    const auto qt = ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, calm_regime(), cfg);
    CHECK(qt.reason == ares::kFeeFloor);
    CHECK(!qt.bid_on && !qt.ask_on);
    auto r = calm_regime();
    r.sigma_bps[0] = 1e-6;
    r.k[0] = 1e9;
    const auto tight = ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, r, base_cfg());
    CHECK(tight.ask - tight.bid >= 2 * 0.01 - 1e-9);
}

TEST(post_only_clamp) {
    const auto qt = ares::compute_quotes({50000.0, -0.009, 0.0, 49990.0, 49990.5}, calm_regime(), base_cfg());
    CHECK(qt.bid <= 49990.5 - 0.01 + 1e-9);
    CHECK(qt.ask >= 49990.0 + 0.01 - 1e-9);
}

TEST(entropy_and_health_multipliers) {
    double certain[3] = {1.0, 0.0, 0.0};
    double uniform[3] = {1.0 / 3, 1.0 / 3, 1.0 / 3};
    CHECK_NEAR(ares::normalized_entropy(certain, 3), 0.0, 1e-15);
    CHECK_NEAR(ares::normalized_entropy(uniform, 3), 1.0, 1e-12);
    const double half[2] = {0.5, 0.5};
    const double quarter[4] = {0.25, 0.25, 0.25, 0.25};
    CHECK_NEAR(ares::normalized_entropy(half, 2), 1.0, 1e-12);  // normalised by ln K for any K
    CHECK_NEAR(ares::normalized_entropy(quarter, 4), 1.0, 1e-12);
    CHECK_NEAR(ares::normalized_entropy(certain, 1), 0.0, 0.0);
    auto r = calm_regime();
    r.pi[0] = 0.5;
    r.pi[1] = 0.5;
    r.pi[2] = 0.0;
    auto cfg = base_cfg();
    const auto plain = ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, r, cfg);
    cfg.c_entropy_spread = 1.0;
    cfg.c_entropy_size = 0.5;
    const auto wide = ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, r, cfg);
    CHECK_NEAR(wide.total_spread, plain.total_spread * (1.0 + wide.entropy), 1e-9);
    CHECK(wide.bid_size < plain.bid_size);
    cfg = base_cfg();
    cfg.spread_multiplier = 1.5;
    cfg.size_multiplier = 0.5;
    const auto amber = ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, r, cfg);
    CHECK_NEAR(amber.total_spread, 1.5 * plain.total_spread, 1e-9);
    CHECK_NEAR(amber.bid_size, 0.5 * plain.bid_size, 1e-12);
}

TEST(regime_count_two_and_four_states) {
    // The liquidation regime is always the last state, whatever K is.
    auto cfg = base_cfg();
    ares::RegimeInputs two;
    two.n = 2;
    two.pi[0] = 0.3;
    two.pi[1] = 0.7;
    two.sigma_bps[0] = 2.0;
    two.sigma_bps[1] = 9.0;
    two.k[0] = two.k[1] = 1.0;
    CHECK(ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, two, cfg).reason == ares::kPulledLiquidation);
    two.pi[0] = 0.7;
    two.pi[1] = 0.3;
    const auto q2 = ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, two, cfg);
    CHECK(q2.bid_on && q2.ask_on);
    const double s2 = 50000.0 * 1e-4;
    CHECK_NEAR(q2.sigma, std::sqrt(0.7 * (2.0 * s2) * (2.0 * s2) + 0.3 * (9.0 * s2) * (9.0 * s2)), 1e-12);

    ares::RegimeInputs four;
    four.n = 4;
    const double pi4[4] = {0.4, 0.3, 0.2, 0.1};
    for (int i = 0; i < 4; ++i) {
        four.pi[i] = pi4[i];
        four.sigma_bps[i] = 1.0 + i;
        four.k[i] = 2.0 - 0.4 * i;
    }
    const auto q4 = ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, four, cfg);
    CHECK_NEAR(q4.k_eff, 0.4 * 2.0 + 0.3 * 1.6 + 0.2 * 1.2 + 0.1 * 0.8, 1e-12);
    CHECK_NEAR(q4.entropy, ares::normalized_entropy(pi4, 4), 0.0);
    four.pi[3] = 0.65;
    four.pi[0] = 0.0;
    four.pi[1] = 0.2;
    four.pi[2] = 0.15;
    CHECK(ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, four, cfg).reason == ares::kPulledLiquidation);

    ares::RegimeInputs bad = two;
    bad.n = 5;
    CHECK(ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, bad, cfg).reason == ares::kBadInput);
    bad.n = 0;
    CHECK(ares::compute_quotes({50000.0, 0.0, 0.0, 0.0, 0.0}, bad, cfg).reason == ares::kBadInput);
}
