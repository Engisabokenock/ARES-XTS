#include <algorithm>
#include <cmath>
#include <random>

#include "ares/features.hpp"
#include "harness.hpp"

namespace {

ares::OrderBook sample_book() {
    ares::OrderBook b;
    b.set_bid(100.0, 2.0);
    b.set_bid(99.0, 3.0);
    b.set_bid(98.0, 5.0);
    b.set_ask(101.0, 1.0);
    b.set_ask(102.0, 4.0);
    b.set_ask(103.0, 6.0);
    return b;
}

}  // namespace

using Side = std::vector<ares::Level>;
static std::vector<double> unit() { return std::vector<double>(8, 1.0); }

TEST(ofi_same_price_new_price_vanished_price) {
    // Same price: change in volume; new price: +v; vanished price: -v_prev.
    CHECK_NEAR(ares::bid_flow({{100, 5}}, {{100, 3}}, 3, unit()), -2.0, 0);
    CHECK_NEAR(ares::bid_flow({{100, 5}}, {{101, 3}, {100, 5}}, 3, unit()), 3.0, 0);
    CHECK_NEAR(ares::bid_flow({{100, 5}, {99, 7}}, {{99, 7}}, 3, unit()), -5.0, 0);
    // Asks mirror: a lower ask is new selling pressure on the ask side.
    CHECK_NEAR(ares::ask_flow({{101, 2}}, {{100, 4}, {101, 2}}, 3, unit()), 4.0, 0);
    CHECK_NEAR(ares::ask_flow({{101, 2}, {102, 1}}, {{102, 1}}, 3, unit()), -2.0, 0);
}

TEST(ofi_insert_at_top_counts_only_the_new_order) {
    // A 1 BTC bid joins above the touch; nothing else changes. By rank, level 1
    // would compare 100 against 99 and count the resting 2 BTC as new flow.
    const Side prev{{100, 2}, {99, 3}}, curr{{100.5, 1}, {100, 2}};
    CHECK_NEAR(ares::bid_flow(prev, curr, 2, unit()), 1.0, 0);
}

TEST(ofi_top_consumed_counts_only_the_removed_level) {
    // The 100 bid is taken out. By rank every level would shift and count as withdrawn.
    const Side prev{{100, 2}, {99, 3}, {98, 5}}, curr{{99, 3}, {98, 5}, {97, 4}};
    CHECK_NEAR(ares::bid_flow(prev, curr, 3, unit()), -2.0, 0);
}

TEST(ofi_level_leaving_the_view_is_not_a_cancel) {
    // 99 is pushed out of the 2-level view, and 97 enters a view that showed only
    // down to 98: neither is flow, the walk stops where a view goes blind.
    CHECK_NEAR(ares::bid_flow({{100, 2}, {99, 3}}, {{100.5, 1}, {100, 2}}, 2, unit()), 1.0, 0);
    CHECK_NEAR(ares::bid_flow({{100, 2}, {98, 5}}, {{98, 5}, {97, 4}}, 2, unit()), -2.0, 0);
    // A short (untruncated) view shows the whole side, so a deep cancel is real flow.
    CHECK_NEAR(ares::bid_flow({{100, 2}, {99, 3}, {98, 5}}, {{100, 2}, {98, 5}}, 3, unit()), -3.0, 0);
}

TEST(ofi_weights_follow_the_rank_of_the_price_walked) {
    const std::vector<double> w{1.0, 0.5, 0.25, 0.125};
    // 100.5 is walked first (w 1), then 100 (+1 BTC, w 0.5).
    CHECK_NEAR(ares::bid_flow({{100, 2}, {99, 3}}, {{100.5, 1}, {100, 3}}, 2, w), 1.5, 0);
}

TEST(microprice_and_imbalance) {
    // Thin ask queue pulls the microprice toward the ask.
    const double mp = ares::microprice(100.0, 9.0, 101.0, 1.0);
    CHECK_NEAR(mp, (100.0 * 1.0 + 101.0 * 9.0) / 10.0, 1e-12);
    CHECK(mp > 100.5);
    auto b = sample_book();
    CHECK_NEAR(ares::depth_imbalance(b.bids(2), b.asks(2)), 0.0, 1e-12);
    CHECK_NEAR(ares::depth_imbalance(b.bids(1), b.asks(1)), 1.0 / 3.0, 1e-12);
}

TEST(feature_engine_multilevel_ofi) {
    ares::FeatureConfig cfg;
    cfg.levels = 2;
    cfg.ofi_level_decay = 0.5;  // weights 2/3, 1/3
    ares::FeatureEngine fe(cfg);
    auto b = sample_book();
    CHECK(!fe.update(b, 0.0).ready);
    // Level 0 bid volume +1, level 1 ask volume +1.
    b.set_bid(100.0, 3.0);
    b.set_ask(102.0, 5.0);
    const auto& f = fe.update(b, 0.1);
    CHECK(f.ready);
    CHECK_NEAR(f.ofi, (2.0 / 3.0) * 1.0 + (1.0 / 3.0) * (0.0 - 1.0), 1e-12);
    // First observation: the |OFI| EWMA equals |OFI|, so the normalised value is the sign.
    CHECK_NEAR(f.ofi_norm, 1.0, 1e-12);
    CHECK(f.sigma > 0.0);
    CHECK_NEAR(f.sigma, f.microprice * std::sqrt(f.var_rate), 1e-12);
}

TEST(feature_engine_volatility_units) {
    // One log-return r over dt seconds: first variance estimate is r^2 / dt.
    ares::FeatureEngine fe;
    ares::OrderBook b;
    b.set_bid(100.0, 1.0);
    b.set_ask(100.02, 1.0);
    fe.update(b, 0.0);
    const double mp0 = ares::microprice(100.0, 1.0, 100.02, 1.0);
    b.set_bid(100.0, 0.0);
    b.set_bid(100.01, 1.0);
    b.set_ask(100.02, 0.0);
    b.set_ask(100.03, 1.0);
    const auto& f = fe.update(b, 0.5);
    const double r = std::log(f.microprice / mp0);
    CHECK_NEAR(f.var_rate, r * r / 0.5, 1e-15);
}

TEST(feature_engine_rejects_invalid_book) {
    ares::FeatureEngine fe;
    ares::OrderBook b;
    b.set_bid(100.0, 1.0);
    CHECK(!fe.update(b, 0.0).ready);  // one-sided
    b.set_ask(100.0, 1.0);
    CHECK(!fe.update(b, 0.1).ready);  // locked
}

// Property: mirroring the book (a bid at p becomes an ask at C - p and vice versa)
// swaps the roles of the two sides, so it negates the OFI and the depth imbalance
// and reflects the microprice, on every step of a random walk.
TEST(feature_engine_property_mirroring_the_book_negates_ofi) {
    constexpr double C = 2000.0;  // integer prices: C - p is exact
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    ares::FeatureConfig cfg;
    cfg.levels = 5;
    cfg.imbalance_levels = 3;
    ares::FeatureEngine fe(cfg), fm(cfg);
    ares::OrderBook b, m;
    for (int d = 1; d <= 8; ++d) {
        b.set_bid(1000.0 - d, 1.0);
        b.set_ask(1000.0 + d, 1.0);
        m.set_ask(C - (1000.0 - d), 1.0);
        m.set_bid(C - (1000.0 + d), 1.0);
    }
    bool negated = true, reflected = true;
    int ready = 0, nonzero = 0;
    for (int step = 0; step < 5000; ++step) {
        const bool bid = u(rng) < 0.5;
        const double qty = u(rng) < 0.3 ? 0.0 : 0.25 * std::floor(1.0 + 20.0 * u(rng));
        const double off = std::floor(1.0 + 12.0 * u(rng));
        if (bid) {
            const double p = std::min(b.best_ask().price - off, 1000.0 + off - 6.0);
            b.set_bid(p, qty);
            m.set_ask(C - p, qty);
        } else {
            const double p = std::max(b.best_bid().price + off, 1000.0 - off + 6.0);
            b.set_ask(p, qty);
            m.set_bid(C - p, qty);
        }
        const double t = 0.1 * step;
        const auto& f = fe.update(b, t);
        const auto& g = fm.update(m, t);
        if (f.ready != g.ready) negated = false;
        if (!f.ready) continue;
        ++ready;
        if (f.ofi != 0.0) ++nonzero;
        negated = negated && g.ofi == -f.ofi && g.imbalance == -f.imbalance;
        reflected = reflected && std::fabs(g.microprice - (C - f.microprice)) < 1e-9;
    }
    CHECK(negated);
    CHECK(reflected);
    CHECK(ready > 4000);
    CHECK(nonzero > 2000);
}

// A resync or an invalid book in between: no OFI or return is computed across the
// break, ready drops until two valid states are seen again, and the variance EWMA
// keeps its history instead of starting from zero.
TEST(feature_engine_does_not_diff_across_a_break) {
    ares::FeatureConfig cfg;
    cfg.levels = 2;
    ares::FeatureEngine fe(cfg);
    auto b = sample_book();
    fe.update(b, 0.0);
    b.set_bid(100.0, 3.0);  // a little flow so var_rate and the |OFI| EWMA are live
    b.set_ask(101.0, 0.0);
    b.set_ask(100.5, 1.0);
    const double var_before = fe.update(b, 0.1).var_rate;
    CHECK(fe.last().ready && var_before > 0.0);

    // The book goes one-sided (mid-resync), then comes back completely different.
    ares::OrderBook half;
    half.set_bid(100.0, 1.0);
    CHECK(!fe.update(half, 0.2).ready);
    ares::OrderBook fresh;
    fresh.set_bid(90.0, 50.0);
    fresh.set_ask(91.0, 70.0);
    const auto& f = fe.update(fresh, 0.3);
    CHECK(!f.ready);                          // first state after the break
    CHECK_NEAR(f.var_rate, var_before, 0.0);  // history kept, no return across the gap
    fresh.set_bid(90.0, 51.0);
    const auto& g = fe.update(fresh, 0.4);
    CHECK(g.ready);
    CHECK_NEAR(g.ofi, (1.0 / 1.7) * 1.0, 1e-12);  // only the 1 BTC of new flow (w0 = 1/1.7)

    // break_continuity() does the same for a resync the engine is told about.
    fe.break_continuity();
    CHECK(!fe.last().ready);
    fresh.set_bid(90.0, 500.0);
    CHECK(!fe.update(fresh, 0.5).ready);
    CHECK(fe.update(fresh, 0.6).ofi == 0.0);
}
