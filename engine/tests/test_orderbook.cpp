#include "ares/orderbook.hpp"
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
