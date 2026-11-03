#include <cmath>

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
