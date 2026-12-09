// Almgren–Chriss unwinding (ares/unwind.hpp) and its use by the engine's kill
// switch and inventory-cap breach. The Python reference and its equivalence test
// are strategy/ares/execution/almgren_chriss.py and tests/test_almgren_chriss.py.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "ares/capi.h"
#include "ares/simulator.hpp"
#include "ares/unwind.hpp"
#include "harness.hpp"

namespace {

using ares::Side;

ares::EngineConfig unwind_config() {
    auto c = ares::parse_config(ares::json::parse(ares_test::repo_file("config/base.json")));
    c.require_validation = false;
    c.min_notional_usdt = 0.0;
    c.maker_fee_rate = 0.0;
    c.taker_fee_rate = 0.0;
    return c;
}

ares::Params example_params() { return ares::parse_params_text(ares_test::repo_file("config/params/example.json")); }

struct Day {
    std::vector<std::int64_t> ts;
    std::vector<std::int32_t> kind, side;
    std::vector<double> px, qty;
    void add(double t_s, int k, int s, double p, double q) {
        ts.push_back(static_cast<std::int64_t>(std::llround(t_s * 1e9)));
        kind.push_back(k);
        side.push_back(s);
        px.push_back(p);
        qty.push_back(q);
    }
    // A full snapshot: one level each side with the given visible size.
    void book(double t, double bid, double ask, double size) {
        add(t, ares::kEvBookClear, 0, 0, 0);
        add(t, ares::kEvBookLevel, 0, bid, size);
        add(t, ares::kEvBookLevel, 1, ask, size);
    }
    void calm(double t) {
        add(t, ares::kEvRegime, 0, 1.0, 0);
        add(t, ares::kEvRegime, 1, 0.0, 0);
        add(t, ares::kEvRegime, 2, 0.0, 0);
    }
    ares::EventColumns columns() const {
        return {static_cast<std::int64_t>(ts.size()), ts.data(), kind.data(), side.data(), px.data(), qty.data()};
    }
};

}  // namespace

TEST(ac_fraction_endpoints_shape_and_closed_form) {
    CHECK(ares::ac_fraction(0.0, 30.0, 0.1) == 1.0);
    CHECK(ares::ac_fraction(30.0, 30.0, 0.1) == 0.0);
    CHECK(ares::ac_fraction(5.0, 0.0, 0.1) == 0.0);  // T = 0: everything at once
    // kappa -> 0 is the straight line (TWAP).
    CHECK_NEAR(ares::ac_fraction(7.5, 30.0, 0.0), 0.75, 1e-15);
    CHECK_NEAR(ares::ac_fraction(7.5, 30.0, 1e-12), 0.75, 1e-9);
    // The sinh form, and it is front-loaded: below the line for kappa > 0.
    const double k = 0.2, T = 30.0;
    double prev = 1.0;
    for (int i = 1; i < 30; ++i) {
        const double t = i;
        const double f = ares::ac_fraction(t, T, k);
        CHECK_NEAR(f, std::sinh(k * (T - t)) / std::sinh(k * T), 1e-12);
        CHECK(f < prev);
        CHECK(f < 1.0 - t / T);
        prev = f;
    }
    // Very large kappa T stays finite.
    CHECK(std::isfinite(ares::ac_fraction(1.0, 3600.0, 5.0)));
    CHECK_NEAR(ares::ac_kappa(0.001, 5.0, 10.0), std::sqrt(0.001 * 25.0 / 10.0), 1e-15);
    CHECK(ares::ac_kappa(0.0, 5.0, 10.0) == 0.0);
    CHECK_NEAR(ares_ac_fraction(7.5, 30.0, 0.2), ares::ac_fraction(7.5, 30.0, 0.2), 0.0);
}

TEST(unwinder_slices_follow_the_schedule_and_the_participation_cap) {
    ares::UnwindConfig c;
    c.horizon_s = 10.0;
    c.risk_aversion_per_usdt = 0.0;  // TWAP
    c.impact_eta = 1.0;
    c.max_touch_participation = 0.5;
    ares::Unwinder u(c);
    const double lot = 0.00001;
    u.start(0.0, 0.001, 0.0, 5.0, false);
    // Halfway: half should be gone.
    CHECK_NEAR(u.target_abs(5.0), 0.0005, 1e-15);
    CHECK_NEAR(u.slice(5.0, 0.001, 1.0, lot), 0.0005, 1e-12);
    // Participation: at most half the visible depth.
    CHECK_NEAR(u.slice(5.0, 0.001, 0.0004, lot), 0.0002, 1e-12);
    // Nothing due: already at or below the schedule.
    CHECK(u.slice(5.0, 0.0005, 1.0, lot) == 0.0);
    // Below one lot: nothing.
    CHECK(u.slice(5.0, 0.001, 0.000015, lot) == 0.0);
    // Fits the touch: one order for everything, not capped.
    u.start(0.0, 0.001, 0.0, 5.0, true);
    CHECK_NEAR(u.slice(0.0, 0.001, 0.0012, lot), 0.001, 1e-12);
    // Cap breach: down to the floor only.
    u.start(0.0, 0.003, 0.002, 5.0, true);
    CHECK_NEAR(u.slice(0.0, 0.003, 1.0, lot), 0.001, 1e-12);
    CHECK(u.slice(0.0, 0.002, 1.0, lot) == 0.0);
}

TEST(kill_switch_unwinds_in_slices_when_the_touch_is_thin) {
    // Inventory far larger than the visible book: the kill switch must slice
    // instead of sweeping, each slice at most half the visible opposite depth.
    Day d;
    const double size = 0.00004;  // visible size per level
    d.book(0.0, 50000.00, 50000.01, size);
    d.calm(0.0);
    for (int i = 1; i <= 400; ++i) {
        const double t = 0.1 * i;
        d.book(t, 50000.00, 50000.01, size);
        d.calm(t);
        if (i == 3) d.add(t + 0.01, ares::kEvTrade, -1, 49000.0, 1.0);  // fills our bid
        if (i == 6) d.add(t + 0.01, ares::kEvTrade, -1, 49000.0, 1.0);
    }
    auto cfg = unwind_config();
    cfg.quote_size_btc = 0.0005;
    cfg.unwind.horizon_s = 10.0;
    cfg.unwind.max_touch_participation = 0.5;
    auto p = example_params();
    p.daily_loss_usdt = 1000.0;
    p.tau_s = 1.0;
    ares::SimConfig sc;
    sc.exchange_orders_per_10s = 1000;
    sc.decision_interval_s = 0.1;
    std::vector<ares::ExecFill> fills;
    std::vector<ares::StepRecord> recs;
    ares::SimSinks sinks;
    sinks.fill = [&](const ares::ExecFill& f) { fills.push_back(f); };
    sinks.decision = [&](const ares::StepRecord& r, const std::vector<ares::Action>&) { recs.push_back(r); };
    // Kill once some inventory exists: a manual kill injected through the health stop.
    d.add(1.05, ares::kEvHealth, 3, 0, 0);
    // Events must be time-ordered: sort by time, keeping the original order within a time.
    std::vector<std::size_t> idx(d.ts.size());
    for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return d.ts[a] < d.ts[b]; });
    Day s;
    for (std::size_t i : idx) {
        s.ts.push_back(d.ts[i]);
        s.kind.push_back(d.kind[i]);
        s.side.push_back(d.side[i]);
        s.px.push_back(d.px[i]);
        s.qty.push_back(d.qty[i]);
    }
    const auto res = ares::run_backtest(s.columns(), cfg, p, sc, sinks);
    CHECK(res.killed);
    int slices = 0;
    double taken = 0.0;
    for (const auto& f : fills) {
        if (f.liquidity != ares::kTaker) continue;
        ++slices;
        taken += f.qty_btc;
        CHECK(f.qty_btc <= 0.5 * size + 1e-12);  // participation cap
    }
    CHECK(slices >= 5);                                         // sliced, not swept
    CHECK_NEAR(res.final_inventory_btc, 0.0, 0.00001 + 1e-12);  // flat to within one lot by the end
    bool kill_cause = false;
    for (const auto& r : recs) kill_cause |= r.decision.market_cause == ares::kMarketKill;
    CHECK(kill_cause);
    CHECK(taken > 0.0);
}

TEST(cap_breach_unwinds_the_excess_and_keeps_quoting) {
    // A parameter reload lowers q_max below the inventory: the engine sells the excess
    // (market cause = cap breach) and does not stop quoting.
    auto cfg = unwind_config();
    ares::Engine e(cfg);
    auto p = example_params();
    CHECK(e.load_params(p) == ares::kOk);
    const double bp[2] = {50000.00, 49999.99}, bq[2] = {1.0, 1.0};
    const double ap[2] = {50000.01, 50000.02}, aq[2] = {1.0, 1.0};
    e.on_depth(1'000'000'000, true, bp, bq, 2, ap, aq, 2);
    const double calm[3] = {1.0, 0.0, 0.0};
    e.set_regime(calm, 3, 0.0, 0);
    e.on_fill(0.004, 50000.0, 0.0);
    p.q_max_btc = 0.002;
    CHECK(e.load_params(p) == ares::kOk);
    ares::Decision d;
    e.decide(1'100'000'000, d);
    CHECK(d.market_side == -1);
    CHECK(d.market_cause == ares::kMarketCapBreach);
    CHECK_NEAR(d.market_qty_btc, 0.002, 1e-12);  // fits the touch: the whole excess at once
    CHECK(d.reason != ares::kReasonKilled);
    e.on_fill(-0.002, 50000.0, 0.0);
    e.decide(1'200'000'000, d);
    CHECK(d.market_side == 0);  // back at the cap: nothing more to sell
}
