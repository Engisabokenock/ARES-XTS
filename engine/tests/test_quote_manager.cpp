// Quote manager (ares/quote_manager.hpp): rounding, post-only, fee floor,
// minimum size, exposure cap, cancel/replace tolerance, staleness, kill path.

#include <cstdint>

#include "ares/quote_manager.hpp"
#include "harness.hpp"

namespace {

ares::QuoteManagerConfig cfg() {
    ares::QuoteManagerConfig c;
    c.tick_usdt = 0.01;
    c.lot_btc = 0.00001;
    c.min_notional_usdt = 5.0;
    c.maker_fee_rate = 0.0001;
    c.q_max_btc = 0.01;
    c.replace_tolerance_ticks = 2;
    c.stale_s = 5.0;
    return c;
}

ares::Decision quotes(double bid, double ask, double size = 0.001) {
    ares::Decision d;
    d.cancel_all = 0;
    d.reason = ares::kReasonQuote;
    d.bid_px_usdt = bid;
    d.bid_qty_btc = size;
    d.ask_px_usdt = ask;
    d.ask_qty_btc = size;
    return d;
}

// Plan, then "send" every place and cancel; returns the plan.
ares::QuotePlan step(ares::QuoteManager& qm, const ares::Decision& d, std::int64_t& next_id, double bb = 49999.0,
                     double ba = 50001.0, double q = 0.0, double now = 10.0) {
    ares::QuotePlan plan;
    qm.plan(d, now, now, bb, ba, q, plan);
    for (auto id : plan.cancels) qm.on_cancel_sent(id);
    for (const auto& r : plan.places) qm.on_sent(next_id++, r);
    return plan;
}

}  // namespace

TEST(qm_rounds_away_from_the_mid_and_places_both_sides) {
    ares::QuoteManager qm(cfg());
    std::int64_t id = 1;
    const auto plan = step(qm, quotes(49990.017, 50009.993), id);
    CHECK(plan.places.size() == 2 && plan.cancels.empty());
    if (plan.places.size() != 2) return;
    CHECK_NEAR(plan.places[0].px, 49990.01, 1e-9);  // bid rounded down
    CHECK_NEAR(plan.places[1].px, 50010.00, 1e-9);  // ask rounded up
    CHECK_NEAR(plan.places[0].qty, 0.001, 1e-15);
}

TEST(qm_post_only_never_crosses_the_touch) {
    ares::QuoteManager qm(cfg());
    std::int64_t id = 1;
    // A target on or through the opposite touch is pulled back one tick inside it.
    auto plan = step(qm, quotes(50002.0, 50020.0), id, 49999.0, 50001.0);
    CHECK(plan.flags & ares::kPlanPostOnlyClamp);
    CHECK(plan.places.size() == 2);
    for (const auto& r : plan.places)
        if (r.side == ares::Side::Buy) CHECK_NEAR(r.px, 50000.99, 1e-9);
    ares::QuoteManager other(cfg());
    plan = step(other, quotes(49980.0, 49999.0), id, 49999.0, 50001.0);
    CHECK(plan.flags & ares::kPlanPostOnlyClamp);
    for (const auto& r : plan.places)
        if (r.side == ares::Side::Sell) CHECK_NEAR(r.px, 49999.01, 1e-9);
    // Both clamped into each other leaves no room above the fee floor: nothing is sent.
    ares::QuoteManager crossed(cfg());
    plan = step(crossed, quotes(50002.0, 49998.0), id, 49999.0, 50001.0);
    CHECK(plan.places.empty() && (plan.flags & ares::kPlanFeeFloor));
}

TEST(qm_fee_floor_and_minimum_size) {
    auto c = cfg();
    c.maker_fee_rate = 0.001;  // needs a spread above 0.2% of the mid, about 100 USDT
    ares::QuoteManager qm(c);
    std::int64_t id = 1;
    auto plan = step(qm, quotes(49990.0, 50010.0), id);
    CHECK(plan.places.empty() && (plan.flags & ares::kPlanFeeFloor));
    ares::QuoteManager small(cfg());
    plan = step(small, quotes(49990.0, 50010.0, 0.00005), id);  // 0.00005 BTC = 2.5 USDT < 5 min notional
    CHECK(plan.places.empty() && (plan.flags & ares::kPlanMinSize));
    plan = step(small, quotes(49990.0, 50010.0, 0.000004), id);  // below one lot
    CHECK(plan.places.empty());
}

TEST(qm_keeps_orders_within_tolerance_and_replaces_moved_ones) {
    ares::QuoteManager qm(cfg());
    std::int64_t id = 1;
    step(qm, quotes(49990.00, 50010.00), id);
    qm.on_ack(1);
    qm.on_ack(2);
    // One tick away (tolerance is two): kept.
    auto plan = step(qm, quotes(49990.01, 50009.99), id);
    CHECK(plan.places.empty() && plan.cancels.empty() && (plan.flags & ares::kPlanKept));
    // Two ticks away on the bid: cancel and replace; the ask stays.
    plan = step(qm, quotes(49990.02, 50010.00), id);
    CHECK(plan.cancels.size() == 1 && plan.places.size() == 1);
    if (plan.cancels.size() != 1 || plan.places.size() != 1) return;
    CHECK(plan.cancels[0] == 1 && plan.places[0].side == ares::Side::Buy);
    CHECK_NEAR(plan.places[0].px, 49990.02, 1e-9);
    // The cancelled order is still open until its confirmation arrives.
    CHECK_NEAR(qm.open_qty(ares::Side::Buy), 0.002, 1e-15);
    qm.on_cancelled(1);
    CHECK_NEAR(qm.open_qty(ares::Side::Buy), 0.001, 1e-15);
}

TEST(qm_never_cancels_an_unacknowledged_order) {
    ares::QuoteManager qm(cfg());
    std::int64_t id = 1;
    step(qm, quotes(49990.0, 50010.0), id);
    const auto plan = step(qm, quotes(49980.0, 50020.0), id);  // moved, but nothing acked yet
    CHECK(plan.cancels.empty() && plan.places.empty() && (plan.flags & ares::kPlanAwaitingAck));
}

TEST(qm_exposure_cap_counts_open_and_cancelling_orders) {
    auto c = cfg();
    c.q_max_btc = 0.0015;
    c.min_notional_usdt = 1.0;  // the capped size below is 0.0001 BTC, about 5 USDT
    ares::QuoteManager qm(c);
    std::int64_t id = 1;
    auto plan = step(qm, quotes(49990.0, 50010.0), id, 49999.0, 50001.0, 0.0);
    CHECK(plan.places.size() == 2);
    qm.on_ack(1);
    qm.on_ack(2);
    // Replace the bid while long 0.0004: the old 0.001 bid may still fill before its
    // cancel lands, so the new one gets only 0.0015 - 0.0004 - 0.001 = 0.0001.
    plan = step(qm, quotes(49980.0, 50010.0), id, 49999.0, 50001.0, 0.0004);
    CHECK(plan.flags & ares::kPlanExposureCap);
    CHECK(plan.places.size() == 1);
    if (plan.places.size() != 1) return;
    CHECK(plan.places[0].side == ares::Side::Buy);
    CHECK_NEAR(plan.places[0].qty, 0.0001, 1e-12);
    // Worst case: every open buy fills.
    CHECK(0.0004 + qm.open_qty(ares::Side::Buy) <= c.q_max_btc + 1e-12);
}

TEST(qm_stale_book_and_cancel_all_cancel_everything) {
    ares::QuoteManager qm(cfg());
    std::int64_t id = 1;
    step(qm, quotes(49990.0, 50010.0), id);
    qm.on_ack(1);
    qm.on_ack(2);
    ares::QuotePlan plan;
    qm.plan(quotes(49990.0, 50010.0), 20.0, 10.0, 49999.0, 50001.0, 0.0, plan);  // book 10 s old
    CHECK((plan.flags & ares::kPlanStale) && plan.cancels.size() == 2 && plan.places.empty());
    ares::Decision pull;
    pull.cancel_all = 1;
    qm.plan(pull, 10.0, 10.0, 49999.0, 50001.0, 0.0, plan);
    CHECK((plan.flags & ares::kPlanCancelAll) && plan.cancels.size() == 2);
}

TEST(qm_passes_one_flattening_order_at_a_time) {
    ares::QuoteManager qm(cfg());
    ares::Decision kill;
    kill.cancel_all = 1;
    kill.reason = ares::kReasonKilled;
    kill.market_side = -1;
    kill.market_qty_btc = 0.003;
    ares::QuotePlan plan;
    qm.plan(kill, 10.0, 10.0, 49999.0, 50001.0, 0.003, plan);
    CHECK(plan.market && plan.market_side == ares::Side::Sell && plan.market_qty_btc == 0.003);
    qm.on_market_sent();
    qm.plan(kill, 10.1, 10.1, 49999.0, 50001.0, 0.003, plan);
    CHECK(!plan.market);  // the first one is still in flight
    qm.on_market_done();
    qm.plan(kill, 10.2, 10.2, 49999.0, 50001.0, 0.001, plan);
    CHECK(plan.market);
}

TEST(qm_fill_and_reject_reports_update_the_book_of_orders) {
    ares::QuoteManager qm(cfg());
    std::int64_t id = 1;
    step(qm, quotes(49990.0, 50010.0), id);
    qm.on_ack(1);
    qm.on_fill(1, 0.0004);
    CHECK_NEAR(qm.open_qty(ares::Side::Buy), 0.0006, 1e-15);
    qm.on_fill(1, 0.0006);
    CHECK(qm.open_qty(ares::Side::Buy) == 0.0);
    qm.on_reject(2);
    CHECK(qm.orders().empty());
}
