#include "ares/orderbook.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "harness.hpp"
#include "map_orderbook.hpp"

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

TEST(orderbook_best_levels_and_removal) {
    auto b = sample_book();
    CHECK(b.valid());
    CHECK_NEAR(b.best_bid().price, 100.0, 0);
    CHECK_NEAR(b.best_ask().price, 101.0, 0);
    CHECK_NEAR(b.mid(), 100.5, 1e-12);
    b.set_bid(100.0, 0.0);
    CHECK_NEAR(b.best_bid().price, 99.0, 0);
    CHECK(b.bid_levels() == 2);
    b.set_bid(101.0, 1.0);  // locked book
    CHECK(!b.valid());
}

TEST(orderbook_sweep) {
    auto b = sample_book();
    auto s = b.sweep_bids(4.0);  // 2 @ 100 + 2 @ 99
    CHECK_NEAR(s.filled, 4.0, 1e-12);
    CHECK_NEAR(s.notional, 398.0, 1e-9);
    CHECK_NEAR(s.avg_price(), 99.5, 1e-12);
    auto a = b.sweep_asks(100.0);  // more than the book holds
    CHECK_NEAR(a.filled, 11.0, 1e-12);
}

TEST(orderbook_ignores_non_finite_input) {
    auto b = sample_book();
    b.set_bid(std::nan(""), 1.0);
    b.set_ask(104.0, std::numeric_limits<double>::infinity());
    CHECK(b.bid_levels() == 3);
    CHECK(b.ask_levels() == 3);
    CHECK(b.valid());
}

// Property: random valid updates (a bid below the best ask, an ask above the best
// bid, removals anywhere) never cross the book, keep each side strictly sorted,
// and leave the flat book identical to the std::map baseline level for level.
TEST(orderbook_property_never_crossed_and_matches_the_map_book) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    ares::OrderBook flat;
    ares_bench::MapOrderBook ref;
    bool sorted = true, uncrossed = true, same = true;
    for (int step = 0; step < 20000; ++step) {
        const bool bid = u(rng) < 0.5;
        const double qty = u(rng) < 0.3 ? 0.0 : 0.5 + u(rng);
        // Integer ticks around 1000 so prices are exact.
        double p = std::floor(1000.0 + (u(rng) - 0.5) * 200.0);
        if (bid && flat.ask_levels() > 0) p = std::min(p, flat.best_ask().price - 1.0);
        if (!bid && flat.bid_levels() > 0) p = std::max(p, flat.best_bid().price + 1.0);
        if (bid) {
            flat.set_bid(p, qty);
            ref.set_bid(p, qty);
        } else {
            flat.set_ask(p, qty);
            ref.set_ask(p, qty);
        }
        if (flat.bid_levels() > 0 && flat.ask_levels() > 0) uncrossed = uncrossed && flat.valid();
        const auto fb = flat.bids(flat.bid_levels()), fa = flat.asks(flat.ask_levels());
        for (std::size_t i = 1; i < fb.size(); ++i) sorted = sorted && fb[i].price < fb[i - 1].price;
        for (std::size_t i = 1; i < fa.size(); ++i) sorted = sorted && fa[i].price > fa[i - 1].price;
        const auto rb = ref.bids(ref.bid_levels()), ra = ref.asks(ref.ask_levels());
        same = same && fb.size() == rb.size() && fa.size() == ra.size();
        for (std::size_t i = 0; same && i < fb.size(); ++i) same = fb[i].price == rb[i].price && fb[i].qty == rb[i].qty;
        for (std::size_t i = 0; same && i < fa.size(); ++i) same = fa[i].price == ra[i].price && fa[i].qty == ra[i].qty;
    }
    CHECK(uncrossed);
    CHECK(sorted);
    CHECK(same);
    CHECK(flat.bid_levels() > 20 && flat.ask_levels() > 20);  // the walk built a real book
}

TEST(orderbook_depth_cap_keeps_the_best_levels) {
    ares::OrderBook b;
    b.set_max_levels(8);  // slack 3: a side holds 8 to 10 levels
    for (int d = 0; d < 100; ++d) {
        b.set_bid(1000.0 - d, 1.0 + d);     // worst arrives last: rejected once 8 are held
        b.set_ask(1001.0 + (99 - d), 1.0);  // best arrives last: trimmed in batches
    }
    CHECK(b.bid_levels() == 8);
    CHECK(b.ask_levels() >= 8 && b.ask_levels() <= 10);
    const auto bids = b.bids(8), asks = b.asks(8);
    for (int r = 0; r < 8; ++r) {
        CHECK(bids[static_cast<std::size_t>(r)].price == 1000.0 - r);
        CHECK(asks[static_cast<std::size_t>(r)].price == 1001.0 + r);
    }
    b.set_bid(500.0, 1.0);  // past the cap: not stored
    CHECK(b.bid_levels() == 8 && b.bids(9).back().price == 993.0);
    b.set_bid(999.5, 1.0);  // inside the cap: stored
    CHECK(b.bids(2)[1].price == 999.5);
    b.set_bid(1000.0, 0.0);  // removal reveals the next stored level
    CHECK(b.best_bid().price == 999.5);
    b.set_max_levels(3);  // shrinking trims at once
    CHECK(b.bid_levels() == 3 && b.ask_levels() == 3);
    CHECK(b.valid());
}

// Property: with a cap far above the levels read, a random walk near the touch
// leaves the top of the capped book identical to the uncapped map book.
TEST(orderbook_property_capped_top_matches_the_map_book) {
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::geometric_distribution<int> near(0.2);
    ares::OrderBook flat;
    flat.set_max_levels(64);
    ares_bench::MapOrderBook ref;
    bool same = true;
    for (int step = 0; step < 50000; ++step) {
        const bool bid = u(rng) < 0.5;
        const double qty = u(rng) < 0.3 ? 0.0 : 0.5 + u(rng);
        const int d = std::min(near(rng), 40);
        const double p = bid ? 999.0 - d : 1001.0 + d;
        if (bid) {
            flat.set_bid(p, qty);
            ref.set_bid(p, qty);
        } else {
            flat.set_ask(p, qty);
            ref.set_ask(p, qty);
        }
        const auto fb = flat.bids(10), rb = ref.bids(10), fa = flat.asks(10), ra = ref.asks(10);
        same = same && fb.size() == rb.size() && fa.size() == ra.size();
        for (std::size_t i = 0; same && i < fb.size(); ++i) same = fb[i].price == rb[i].price && fb[i].qty == rb[i].qty;
        for (std::size_t i = 0; same && i < fa.size(); ++i) same = fa[i].price == ra[i].price && fa[i].qty == ra[i].qty;
    }
    CHECK(same);
    CHECK(flat.bid_levels() <= 64 + 17 && flat.ask_levels() <= 64 + 17);
}
