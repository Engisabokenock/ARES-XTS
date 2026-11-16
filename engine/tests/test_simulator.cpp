// Simulated exchange (ares/simulator.hpp): queue position, partial fills,
// trade-through and book-cross fills, post-only, latency, rate limits, fees,
// and the backtest runner. Python adds property tests over random streams
// (strategy/tests/test_mm_backtest.py).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "ares/simulator.hpp"
#include "harness.hpp"

namespace {

using ares::ExchangeSim;
using ares::Side;

ares::SimConfig zero_latency() {
    ares::SimConfig c;
    c.exchange_orders_per_10s = 1000;
    return c;
}

// Bid 100.00 x 2, 99.99 x 1; ask 100.02 x 2, 100.03 x 1.
void seed_book(ExchangeSim& ex, double t = 0.0) {
    ex.on_depth(t, true, {{0, 100.00, 2.0}, {0, 99.99, 1.0}, {1, 100.02, 2.0}, {1, 100.03, 1.0}});
    ex.refresh_mid();
}

double filled(const std::vector<ares::ExecFill>& fs) {
    double s = 0.0;
    for (const auto& f : fs) s += f.qty_btc;
    return s;
}

}  // namespace

TEST(sim_order_joins_the_back_of_its_level) {
    ExchangeSim ex(zero_latency(), 0.0, 0.0, 1000.0);
    seed_book(ex);
    const auto id = ex.send_limit(0.0, Side::Buy, 100.00, 0.5);
    ex.advance(0.0);
    ExchangeSim::OrderView o{};
    CHECK(ex.order(id, o));
    CHECK_NEAR(o.queue_ahead, 2.0, 0);
    // 1.5 traded at our price: all of it goes to the queue ahead.
    ex.on_trade(1.0, -1, 100.00, 1.5);
    CHECK(ex.new_fills().empty());
    CHECK(ex.order(id, o));
    CHECK_NEAR(o.queue_ahead, 0.5, 1e-15);
    // 0.7 more: 0.5 finishes the queue, 0.2 fills us (partial fill).
    ex.on_trade(2.0, -1, 100.00, 0.7);
    CHECK(ex.new_fills().size() == 1);
    CHECK_NEAR(filled(ex.new_fills()), 0.2, 1e-12);
    CHECK(ex.new_fills()[0].cause == ares::kFillAtPrice);
    CHECK_NEAR(ex.new_fills()[0].queue_ahead_btc, 0.0, 0);
    CHECK(ex.order(id, o));
    CHECK_NEAR(o.remaining, 0.3, 1e-12);
    // A trade at a worse price than our bid on the other side of it does nothing; at a
    // price below our bid it is a trade-through, filled up to its size.
    ex.new_fills().clear();
    ex.on_trade(3.0, -1, 99.99, 1.0);
    CHECK_NEAR(filled(ex.new_fills()), 0.3, 1e-12);
    CHECK(ex.new_fills()[0].cause == ares::kFillThrough);
    CHECK(!ex.order(id, o));  // completely filled: gone
}

TEST(sim_buy_aggressor_never_fills_a_bid) {
    ExchangeSim ex(zero_latency(), 0.0, 0.0, 1000.0);
    seed_book(ex);
    ex.send_limit(0.0, Side::Buy, 100.00, 0.5);
    ex.advance(0.0);
    ex.on_trade(1.0, +1, 99.0, 10.0);
    CHECK(ex.new_fills().empty());
}

TEST(sim_cancels_move_the_queue_up_proportionally) {
    ExchangeSim ex(zero_latency(), 0.0, 0.0, 1000.0);
    seed_book(ex);
    const auto id = ex.send_limit(0.0, Side::Buy, 100.00, 0.5);
    ex.advance(0.0);
    // The level drops from 2.0 to 1.0 with no trade: half the queue cancelled.
    ex.on_depth(1.0, false, {{0, 100.00, 1.0}});
    ExchangeSim::OrderView o{};
    CHECK(ex.order(id, o));
    CHECK_NEAR(o.queue_ahead, 1.0, 1e-12);
    // A trade of 0.4 at our price, then the depth shows 0.6: fully explained by the
    // trade, so no cancel and no extra move.
    ex.on_trade(2.0, -1, 100.00, 0.4);
    ex.on_depth(2.1, false, {{0, 100.00, 0.6}});
    CHECK(ex.order(id, o));
    CHECK_NEAR(o.queue_ahead, 0.6, 1e-12);
    // New volume joins behind us.
    ex.on_depth(3.0, false, {{0, 100.00, 5.0}});
    CHECK(ex.order(id, o));
    CHECK_NEAR(o.queue_ahead, 0.6, 1e-12);
    // The level vanishes: nothing can be ahead any more.
    ex.on_depth(4.0, false, {{0, 100.00, 0.0}});
    CHECK(ex.order(id, o));
    CHECK_NEAR(o.queue_ahead, 0.0, 0);
}

TEST(sim_inside_the_spread_has_no_queue_and_book_cross_fills) {
    ExchangeSim ex(zero_latency(), 0.0, 0.0, 1000.0);
    seed_book(ex);
    const auto id = ex.send_limit(0.0, Side::Buy, 100.01, 0.5);  // improves the bid
    ex.advance(0.0);
    ExchangeSim::OrderView o{};
    CHECK(ex.order(id, o));
    CHECK_NEAR(o.queue_ahead, 0.0, 0);
    // The ask comes down onto our price with 0.3: that seller would have hit us.
    ex.on_depth(1.0, false, {{1, 100.01, 0.3}});
    CHECK_NEAR(filled(ex.new_fills()), 0.3, 1e-12);
    CHECK(ex.new_fills()[0].cause == ares::kFillBookCross);
    CHECK(ex.new_fills()[0].px_usdt == 100.01);  // at our limit, never better for the seller
}

TEST(sim_post_only_rejects_a_crossing_order) {
    ExchangeSim ex(zero_latency(), 0.0, 0.0, 1000.0);
    seed_book(ex);
    ex.send_limit(0.0, Side::Buy, 100.02, 0.5);  // at the best ask: would take
    ex.send_limit(0.0, Side::Sell, 100.00, 0.5);
    ex.advance(0.0);
    CHECK(ex.resting_orders() == 0);
    CHECK(ex.post_only_rejects() == 2);
    int rejects = 0;
    ex.deliver(1.0, [&](const ares::Report& r) {
        if (r.type == ares::ReportType::Reject && r.reject == ares::RejectReason::PostOnly) ++rejects;
    });
    CHECK(rejects == 2);
}

TEST(sim_latency_delays_orders_cancels_and_reports) {
    ares::SimConfig c = zero_latency();
    c.place_latency_s = 0.15;
    c.cancel_latency_s = 0.25;
    c.report_latency_s = 0.05;
    ExchangeSim ex(c, 0.0, 0.0, 1000.0);
    seed_book(ex);
    const auto id = ex.send_limit(0.0, Side::Sell, 100.02, 0.5);
    ex.advance(0.1);
    ex.on_trade(0.1, +1, 100.03, 5.0);  // through our price, but the order is still travelling
    CHECK(ex.new_fills().empty());
    ex.advance(0.2);  // arrived at 0.15
    int acks = 0;
    ex.deliver(0.19, [&](const ares::Report&) { ++acks; });
    CHECK(acks == 0);  // ack happens at 0.15, reaches us at 0.20
    ex.deliver(0.20, [&](const ares::Report& r) { acks += r.type == ares::ReportType::Ack; });
    CHECK(acks == 1);
    // Cancel sent at 1.0 lands at 1.25: a trade-through at 1.1 still fills the order.
    ex.send_cancel(1.0, id);
    ex.advance(1.1);
    ex.on_trade(1.1, +1, 100.03, 0.2);
    CHECK_NEAR(filled(ex.new_fills()), 0.2, 1e-12);
    ex.advance(1.3);
    CHECK(ex.resting_orders() == 0);
    bool cancelled = false;
    ex.deliver(2.0, [&](const ares::Report& r) {
        if (r.type == ares::ReportType::Cancelled) {
            cancelled = true;
            CHECK_NEAR(r.qty_btc, 0.3, 1e-12);  // what was left when the cancel landed
            CHECK_NEAR(r.t_s, 1.30, 1e-12);
        }
    });
    CHECK(cancelled);
}

TEST(sim_exchange_rate_limit_rejects_excess_orders) {
    ares::SimConfig c = zero_latency();
    c.exchange_orders_per_10s = 2;
    ExchangeSim ex(c, 0.0, 0.0, 1000.0);
    seed_book(ex);
    for (int i = 0; i < 3; ++i) ex.send_limit(0.0, Side::Buy, 99.0 - i * 0.01, 0.1);
    ex.advance(0.0);
    CHECK(ex.resting_orders() == 2);
    CHECK(ex.rate_limited() == 1);
    ex.send_limit(10.0, Side::Buy, 98.0, 0.1);  // the window has rolled
    ex.advance(10.0);
    CHECK(ex.resting_orders() == 3);
}

TEST(sim_fees_market_sweep_and_cash_conservation) {
    ExchangeSim ex(zero_latency(), 0.001, 0.002, 1000.0);
    seed_book(ex);
    ex.send_limit(0.0, Side::Buy, 100.00, 0.5);
    ex.advance(0.0);
    ex.on_trade(1.0, -1, 99.99, 1.0);  // trade-through: maker fill 0.5 at 100.00
    // Market sell of 2.5 sweeps bids 100.00 x 2 and 99.99 x 0.5 at the taker fee.
    ex.send_market(2.0, Side::Sell, 2.5);
    ex.advance(2.0);
    const auto& fs = ex.new_fills();
    CHECK(fs.size() == 3);
    double cash = 1000.0, q = 0.0, fees = 0.0;
    for (const auto& f : fs) {
        const double sgn = f.side == Side::Buy ? 1.0 : -1.0;
        const double rate = f.liquidity == ares::kMaker ? 0.001 : 0.002;
        CHECK_NEAR(f.fee_usdt, rate * f.px_usdt * f.qty_btc, 1e-15);
        cash -= sgn * f.px_usdt * f.qty_btc + f.fee_usdt;
        q += sgn * f.qty_btc;
        fees += f.fee_usdt;
    }
    CHECK(fs[1].liquidity == ares::kTaker && fs[1].cause == ares::kFillMarket);
    CHECK_NEAR(fs[1].px_usdt, 100.00, 0);
    CHECK_NEAR(fs[2].px_usdt, 99.99, 0);
    CHECK_NEAR(ex.account().cash(), cash, 1e-9);
    CHECK_NEAR(ex.account().inventory(), q, 1e-12);
    CHECK_NEAR(ex.account().fees(), fees, 1e-12);
    CHECK_NEAR(q, -2.0, 1e-12);
}

TEST(sim_market_order_on_an_empty_side_is_rejected) {
    ExchangeSim ex(zero_latency(), 0.0, 0.0, 1000.0);
    ex.on_depth(0.0, true, {{0, 100.0, 1.0}});
    ex.send_market(0.0, Side::Buy, 1.0);
    ex.advance(0.0);
    CHECK(ex.new_fills().empty());
    bool rejected = false, done = false;
    ex.deliver(1.0, [&](const ares::Report& r) {
        rejected |= r.type == ares::ReportType::Reject && r.reject == ares::RejectReason::NoLiquidity;
        done |= r.type == ares::ReportType::MarketDone;
    });
    CHECK(rejected && done);
}

TEST(sim_config_is_validated) {
    const auto c = ares::parse_sim_config(ares::json::parse(ares_test::repo_file("config/sim.json")));
    CHECK_NEAR(c.place_latency_s, 0.15, 1e-15);
    CHECK(c.exchange_orders_per_10s == 50);
    bool threw = false;
    try {
        ares::parse_sim_config(ares::json::parse(
            R"({"schema":1,"place_latency_ms":1,"cancel_latency_ms":1,"report_latency_ms":1,"decision_interval_ms":1,
                "exchange_orders_per_10s":5,"flatten_on_kill":true,"equity_sample_ms":1000,"typo_ms":3})"));
    } catch (const ares::ConfigError&) {
        threw = true;
    }
    CHECK(threw);  // unknown settings are refused, not ignored
}

namespace {

// A small columnar day built in C++ for the runner tests.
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
    // One-level book: the previous best levels are removed unless they are the new ones.
    void book(double t, double bid, double ask, bool replace = false) {
        if (replace) {
            add(t, ares::kEvBookClear, 0, 0, 0);
        } else {
            if (prev_bid > 0.0 && prev_bid != bid) add(t, ares::kEvBookLevel, 0, prev_bid, 0.0);
            if (prev_ask > 0.0 && prev_ask != ask) add(t, ares::kEvBookLevel, 1, prev_ask, 0.0);
        }
        add(t, ares::kEvBookLevel, 0, bid, 1.0);
        add(t, ares::kEvBookLevel, 1, ask, 1.0);
        prev_bid = bid;
        prev_ask = ask;
    }
    double prev_bid = 0.0, prev_ask = 0.0;
    void regime(double t, double p0, double p1, double p2) {
        add(t, ares::kEvRegime, 0, p0, 0);
        add(t, ares::kEvRegime, 1, p1, 0);
        add(t, ares::kEvRegime, 2, p2, 0);
    }
    ares::EventColumns columns() const {
        return {static_cast<std::int64_t>(ts.size()), ts.data(), kind.data(), side.data(), px.data(), qty.data()};
    }
};

ares::EngineConfig offline_config() {
    auto c = ares::parse_config(ares::json::parse(ares_test::repo_file("config/base.json")));
    c.require_validation = false;
    // 0.0001 BTC near 50 000 USDT is just under the 5 USDT live minimum notional.
    c.min_notional_usdt = 1.0;
    return c;
}

ares::Params example_params() { return ares::parse_params_text(ares_test::repo_file("config/params/example.json")); }

std::uint64_t bits(double x) {
    std::uint64_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

}  // namespace

TEST(runner_quotes_fills_and_accounts) {
    Day d;
    d.book(0.0, 50000.00, 50000.01, true);
    d.regime(0.0, 1.0, 0.0, 0.0);
    for (int i = 1; i <= 20; ++i) {
        const double t = 0.1 * i;
        d.book(t, 50000.00, 50000.01);
        d.regime(t, 1.0, 0.0, 0.0);
    }
    // Big trades far through both sides (the example parameters quote about 75 USDT
    // either side of the mid): whatever we quote fills.
    d.add(2.5, ares::kEvTrade, -1, 49000.0, 1.0);
    d.add(2.6, ares::kEvTrade, +1, 51000.0, 1.0);
    d.book(3.0, 50000.00, 50000.01);
    auto sc = zero_latency();
    sc.equity_sample_s = 0.5;
    std::vector<ares::ExecFill> fills;
    int samples = 0;
    ares::SimSinks sinks;
    sinks.fill = [&](const ares::ExecFill& f) { fills.push_back(f); };
    sinks.equity = [&](const ares::EquityPoint&) { ++samples; };
    const auto s = ares::run_backtest(d.columns(), offline_config(), example_params(), sc, sinks);
    CHECK(s.n_orders >= 2);
    CHECK(s.n_fills == 2 && s.n_maker_fills == 2);
    CHECK(static_cast<std::int64_t>(fills.size()) == s.n_fills);
    CHECK(samples == 6);  // t = 0.5, ..., 3.0 (no sample before the first book)
    double cash = 1000.0, q = 0.0;
    for (const auto& f : fills) {
        const double sgn = f.side == Side::Buy ? 1.0 : -1.0;
        cash -= sgn * f.px_usdt * f.qty_btc + f.fee_usdt;
        q += sgn * f.qty_btc;
        CHECK(f.side == Side::Buy ? f.px_usdt <= f.limit_px_usdt : f.px_usdt >= f.limit_px_usdt);
    }
    CHECK_NEAR(s.final_cash_usdt, cash, 1e-9);
    CHECK_NEAR(s.final_inventory_btc, q, 1e-15);
    CHECK_NEAR(s.pnl_usdt, cash + q * s.final_mid_usdt - 1000.0, 1e-9);
    if (fills.size() == 2) CHECK(fills[0].px_usdt < fills[1].px_usdt);  // bought below where we sold
}

TEST(runner_refuses_bad_events) {
    const auto cfg = offline_config();
    const auto p = example_params();
    const auto sc = zero_latency();
    Day back;
    back.book(1.0, 100.0, 100.01, true);
    back.book(0.5, 100.0, 100.01);
    bool threw = false;
    try {
        ares::run_backtest(back.columns(), cfg, p, sc);
    } catch (const ares::SimError& e) {
        threw = e.status() == ares::kErrValidation;
    }
    CHECK(threw);  // time going backwards
    Day short_regime;
    short_regime.add(0.0, ares::kEvRegime, 0, 0.5, 0);
    short_regime.add(0.0, ares::kEvRegime, 1, 0.5, 0);
    threw = false;
    try {
        ares::run_backtest(short_regime.columns(), cfg, p, sc);
    } catch (const ares::SimError& e) {
        threw = e.status() == ares::kErrValidation;
    }
    CHECK(threw);  // 2 rows for a 3-state model
    auto live = cfg;
    live.require_validation = true;
    auto unvalidated = p;
    unvalidated.dsr = 0.0;
    threw = false;
    try {
        ares::run_backtest(Day{}.columns(), live, unvalidated, sc);
    } catch (const ares::SimError& e) {
        threw = e.status() == ares::kErrValidation;
    }
    CHECK(threw);  // the engine's own refusal surfaces with its status
}

TEST(runner_kill_switch_cancels_and_flattens) {
    // Fill a bid, then crash the price so the daily loss limit fires: the engine
    // cancels everything and flattens with a market order.
    Day d;
    d.book(0.0, 50000.00, 50000.01, true);
    d.regime(0.0, 1.0, 0.0, 0.0);
    d.book(0.1, 50000.00, 50000.01);
    d.add(0.5, ares::kEvTrade, -1, 49000.0, 1.0);  // fills our bid
    for (int i = 1; i <= 30; ++i) {
        const double t = 0.5 + 0.1 * i;
        const double mid = 50000.0 - 200.0 * i;  // falls 6000 USDT
        d.book(t, mid - 0.005, mid + 0.005, true);
        d.regime(t, 1.0, 0.0, 0.0);
    }
    auto p = example_params();
    p.daily_loss_usdt = 0.05;  // a few cents on 0.0001 BTC
    std::vector<ares::ExecFill> fills;
    ares::SimSinks sinks;
    sinks.fill = [&](const ares::ExecFill& f) { fills.push_back(f); };
    const auto s = ares::run_backtest(d.columns(), offline_config(), p, zero_latency(), sinks);
    CHECK(s.killed);
    CHECK(s.n_taker_fills >= 1);
    CHECK_NEAR(s.final_inventory_btc, 0.0, 1e-12);  // flattened
    bool sold_market = false;
    for (const auto& f : fills) sold_market |= f.liquidity == ares::kTaker && f.side == Side::Sell;
    CHECK(sold_market);
}

TEST(runner_is_deterministic_bit_for_bit) {
    Day d;
    d.book(0.0, 50000.00, 50000.01, true);
    double mid = 50000.005;
    std::uint64_t x = 88172645463325252ull;  // xorshift: a fixed pseudo-random walk
    for (int i = 1; i < 3000; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        const double t = 0.1 * i;
        mid += (static_cast<double>(x % 5) - 2.0) * 0.01;
        d.book(t, mid - 0.005, mid + 0.005, (i % 997) == 0);
        const double reach = 1.0 + static_cast<double>((x >> 8) % 6);
        if (x % 3 == 0) d.add(t + 0.05, ares::kEvTrade, (x & 8) ? 1 : -1, mid + ((x & 8) ? reach : -reach), 0.01);
        d.regime(t + 0.06, 0.9, 0.08, 0.02);
    }
    auto sc = zero_latency();
    sc.place_latency_s = sc.cancel_latency_s = sc.report_latency_s = 0.05;
    auto p = example_params();
    p.tau_s = 1.0;  // quotes about 2 USDT from the mid, inside the trades' reach
    auto cfg = offline_config();
    cfg.maker_fee_rate = 0.0;  // the 75 USDT retail fee floor would forbid such tight quotes
    const auto a = ares::run_backtest(d.columns(), cfg, p, sc);
    const auto b = ares::run_backtest(d.columns(), cfg, p, sc);
    CHECK(a.n_fills > 0);
    CHECK(bits(a.pnl_usdt) == bits(b.pnl_usdt));  // the same bits, not merely close
    CHECK(a.n_fills == b.n_fills && a.n_orders == b.n_orders && a.n_cancels == b.n_cancels);
}
