#include "ares/risk.hpp"
#include "harness.hpp"

namespace {

// The README's starting limits, written out: production values come from config/.
ares::RiskLimits limits() {
    ares::RiskLimits l;
    l.q_max = 0.01;
    l.max_notional = 1000.0;
    l.daily_loss = 50.0;
    l.max_drawdown = 0.03;
    l.max_orders_per_min = 20;
    l.pull_threshold = 0.6;
    l.stale_s = 5.0;
    return l;
}

}  // namespace

TEST(risk_continuous_monitoring_kills_without_orders) {
    ares::RiskManager rm(limits(), 1000.0);
    CHECK(rm.on_update(1.0, 1000.0, 0.0, 1.0, 1.0) == ares::RiskState::Ok);
    // Position sits still while price moves against it: no order is sent,
    // but the update-time check must still fire.
    CHECK(rm.on_update(2.0, 949.0, 0.0, 2.0, 2.0) == ares::RiskState::Killed);
    CHECK(rm.reason() == "daily loss limit");
    CHECK(rm.on_update(3.0, 1000.0, 0.0, 3.0, 3.0) == ares::RiskState::Killed);  // latches
    rm.resume(1000.0);
    CHECK(rm.state() == ares::RiskState::Ok);
}

TEST(risk_drawdown_kill) {
    auto lim = limits();
    lim.daily_loss = 1e9;
    ares::RiskManager rm(lim, 1000.0);
    rm.on_update(1.0, 1100.0, 0.0, 1.0, 1.0);
    CHECK(rm.on_update(2.0, 1100.0 * 0.969, 0.0, 2.0, 2.0) == ares::RiskState::Killed);
    CHECK(rm.reason() == "drawdown limit");
}

TEST(risk_pull_on_liquidation_and_stale) {
    ares::RiskManager rm(limits(), 1000.0);
    CHECK(rm.on_update(1.0, 1000.0, 0.7, 1.0, 1.0) == ares::RiskState::Pulled);
    CHECK(rm.on_update(2.0, 1000.0, 0.1, 2.0, 2.0) == ares::RiskState::Ok);
    CHECK(rm.on_update(10.0, 1000.0, 0.1, 10.0, 4.0) == ares::RiskState::Pulled);
    CHECK(rm.reason() == "stale data");
}

TEST(risk_order_checks) {
    auto lim = limits();
    lim.max_orders_per_min = 3;
    ares::RiskManager rm(lim, 1000.0);
    rm.on_update(0.0, 1000.0, 0.0, 0.0, 0.0);
    CHECK(rm.check_order(0.0, ares::Side::Buy, 50000.0, 0.011, 0.0) == ares::Verdict::Reject);   // q_max
    CHECK(rm.check_order(0.0, ares::Side::Buy, 200000.0, 0.006, 0.0) == ares::Verdict::Reject);  // notional
    CHECK(rm.check_order(0.0, ares::Side::Buy, 50000.0, 0.001, 0.0) == ares::Verdict::Approve);
    CHECK(rm.check_order(1.0, ares::Side::Buy, 50000.0, 0.001, 0.001) == ares::Verdict::Approve);
    CHECK(rm.check_order(2.0, ares::Side::Buy, 50000.0, 0.001, 0.002) == ares::Verdict::Approve);
    CHECK(rm.check_order(3.0, ares::Side::Buy, 50000.0, 0.001, 0.003) == ares::Verdict::Reject);  // rate
    CHECK(rm.check_order(61.0, ares::Side::Buy, 50000.0, 0.001, 0.003) == ares::Verdict::Approve);
    // check_limits never consumes the rate budget.
    for (int i = 0; i < 10; ++i) CHECK(rm.check_limits(ares::Side::Buy, 50000.0, 0.001, 0.0) == ares::Verdict::Approve);
}

TEST(risk_flatten_bypasses_kill) {
    ares::RiskManager rm(limits(), 1000.0);
    rm.kill("manual");
    CHECK(rm.check_order(0.0, ares::Side::Buy, 50000.0, 0.001, 0.0) == ares::Verdict::Reject);
    CHECK(rm.check_order(0.0, ares::Side::Sell, 50000.0, 0.005, 0.005) == ares::Verdict::Approve);  // flatten
    CHECK(rm.check_order(0.0, ares::Side::Sell, 50000.0, 0.008, 0.005) == ares::Verdict::Reject);   // would flip
}

TEST(risk_set_limits_keeps_state) {
    ares::RiskManager rm(limits(), 1000.0);
    rm.kill("manual");
    auto l = limits();
    l.q_max = 0.02;
    rm.set_limits(l);
    CHECK(rm.killed());
    CHECK_NEAR(rm.limits().q_max, 0.02, 0);
}

TEST(risk_health_level_pulls_and_kills) {
    ares::RiskManager rm(limits(), 1000.0);
    CHECK(rm.on_update(0.0, 1000.0, 0.0, 0.0, 0.0, ares::kHealthAmber) == ares::RiskState::Ok);
    CHECK(!rm.cancel_all_required());
    CHECK(rm.on_update(0.0, 1000.0, 0.0, 0.0, 0.0, ares::kHealthRed) == ares::RiskState::Pulled);
    CHECK(rm.pull_cause() == ares::PullCause::HealthRed);
    CHECK(rm.cancel_all_required());
    CHECK(rm.on_update(0.0, 1000.0, 0.0, 0.0, 0.0, ares::kHealthGreen) == ares::RiskState::Ok);  // red clears
    CHECK(rm.on_update(0.0, 1000.0, 0.9, 0.0, 0.0, ares::kHealthGreen) == ares::RiskState::Pulled);
    CHECK(rm.pull_cause() == ares::PullCause::Liquidation);
    CHECK(rm.on_update(0.0, 1000.0, 0.0, 0.0, 0.0, ares::kHealthStop) == ares::RiskState::Killed);
    CHECK(rm.on_update(0.0, 1000.0, 0.0, 0.0, 0.0, ares::kHealthGreen) == ares::RiskState::Killed);  // latched
    CHECK(rm.reason() == "model health stop");
}

TEST(risk_flatten_order_only_while_killed) {
    ares::RiskManager rm(limits(), 1000.0);
    CHECK(!rm.flatten_order(0.005, 0.00001).send);
    rm.kill("manual");
    const auto f = rm.flatten_order(0.0050049, 0.00001);
    CHECK(f.send && f.side == ares::Side::Sell);
    CHECK_NEAR(f.qty_btc, 0.005, 1e-12);  // rounded down to the lot: never flips
    const auto g = rm.flatten_order(-0.002, 0.00001);
    CHECK(g.send && g.side == ares::Side::Buy && std::fabs(g.qty_btc - 0.002) < 1e-12);
    CHECK(!rm.flatten_order(0.000004, 0.00001).send);  // dust below one lot
    rm.resume(1000.0);
    CHECK(!rm.flatten_order(0.005, 0.00001).send);
}
