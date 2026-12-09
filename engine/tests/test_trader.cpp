// The Trader (ares/trader.hpp) through the C interface: a loop built only from
// ares_trader_* and ares_xsim_* — what the live runner and the replay gateway do
// between them — reproduces ares_sim_run's decisions and orders exactly. This is
// the C-level half of the live/backtest parity test (the Python half runs the
// real runner over TCP: strategy/tests/test_live_parity.py).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "ares/capi.h"
#include "ares/simulator.hpp"
#include "harness.hpp"

namespace {

struct Day {
    std::vector<std::int64_t> ts;
    std::vector<std::int32_t> kind, side;
    std::vector<double> px, qty;
    double prev_bid = 0.0, prev_ask = 0.0;
    void add(double t_s, int k, int s, double p, double q) {
        ts.push_back(static_cast<std::int64_t>(std::llround(t_s * 1e9)));
        kind.push_back(k);
        side.push_back(s);
        px.push_back(p);
        qty.push_back(q);
    }
    void book(double t, double bid, double ask, bool replace) {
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
    AresEvents events() const {
        return AresEvents{static_cast<int64_t>(ts.size()), ts.data(), kind.data(), side.data(), px.data(), qty.data()};
    }
};

// A pseudo-random walk with trades through the quotes, resyncs, a regime vector
// every 100 ms (sometimes leaning to the liquidation regime) and health changes.
Day walk(int steps) {
    Day d;
    d.book(0.0, 50000.00, 50000.01, true);
    double mid = 50000.005;
    std::uint64_t x = 0x9E3779B97F4A7C15ull;
    for (int i = 1; i < steps; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        const double t = 0.1 * i;
        mid += (static_cast<double>(x % 5) - 2.0) * 0.01;
        d.book(t, mid - 0.005, mid + 0.005, (i % 499) == 0);
        const double reach = 0.5 + static_cast<double>((x >> 8) % 6);
        if (x % 3 == 0) d.add(t + 0.03, ares::kEvTrade, (x & 8) ? 1 : -1, mid + ((x & 8) ? reach : -reach), 0.01);
        const double liq = (x >> 20) % 50 == 0 ? 0.7 : 0.02;
        d.add(t + 0.05, ares::kEvRegime, 0, 0.9 - liq + 0.02, 0);
        d.add(t + 0.05, ares::kEvRegime, 1, 0.08, 0);
        d.add(t + 0.05, ares::kEvRegime, 2, liq, 0);
        if (i == steps / 3) d.add(t + 0.07, ares::kEvHealth, 1, 0, 0);
        if (i == steps / 2) d.add(t + 0.07, ares::kEvHealth, 0, 0, 0);
    }
    return d;
}

std::string config_text(double maker_fee) {
    std::string s = ares_test::repo_file("config/base.json");
    // Offline: the example parameter file carries no passing validation block.
    const std::string key = "\"require_validation\": true";
    s.replace(s.find(key), key.size(), "\"require_validation\": false");
    const std::string fee = "\"maker_fee_rate\": 0.00075";
    s.replace(s.find(fee), fee.size(), "\"maker_fee_rate\": " + std::to_string(maker_fee));
    const std::string mn = "\"min_notional_usdt\": 5";
    s.replace(s.find(mn), mn.size(), "\"min_notional_usdt\": 1");
    return s;
}

std::string params_text() {
    std::string s = ares_test::repo_file("config/params/example.json");
    const std::string tau = "\"tau_s\": ";
    const std::size_t at = s.find(tau);
    const std::size_t end = s.find_first_of(",}", at);
    s.replace(at, end - at, "\"tau_s\": 1.0");
    return s;
}

const char* kSim =
    R"({"schema": 1, "place_latency_ms": 50, "cancel_latency_ms": 50, "report_latency_ms": 50,
        "decision_interval_ms": 100, "exchange_orders_per_10s": 50, "flatten_on_kill": true, "equity_sample_ms": 1000})";

// Bit-exact equality, member by member (a double compares by its bit pattern, so -0.0 and 0.0
// differ, as they would in the records' bytes).
uint64_t bits(double x) {
    uint64_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

bool same(const AresDecisionRecord& a, const AresDecisionRecord& b) {
    return a.ts_ns == b.ts_ns && bits(a.bid_px_usdt) == bits(b.bid_px_usdt) &&
           bits(a.bid_qty_btc) == bits(b.bid_qty_btc) && bits(a.ask_px_usdt) == bits(b.ask_px_usdt) &&
           bits(a.ask_qty_btc) == bits(b.ask_qty_btc) && bits(a.market_qty_btc) == bits(b.market_qty_btc) &&
           a.reason == b.reason && a.quote_flags == b.quote_flags && a.plan_flags == b.plan_flags &&
           a.market_side == b.market_side && a.market_cause == b.market_cause && a.cancel_all == b.cancel_all &&
           a.n_cancels == b.n_cancels && a.n_places == b.n_places && a.n_market == b.n_market &&
           a.n_risk_rejected == b.n_risk_rejected && a.risk_state == b.risk_state && a.reserved == b.reserved;
}

bool same(const AresAction& a, const AresAction& b) {
    return a.ts_ns == b.ts_ns && a.order_id == b.order_id && bits(a.px_usdt) == bits(b.px_usdt) &&
           bits(a.qty_btc) == bits(b.qty_btc) && a.type == b.type && a.side == b.side;
}
// Every member is compared above: a new field changes the size and fails here.
static_assert(sizeof(AresDecisionRecord) == 6 * 8 + 12 * 4, "update same(AresDecisionRecord)");
static_assert(sizeof(AresAction) == 4 * 8 + 2 * 4, "update same(AresAction)");

// The replay loop: exactly the order of operations of run_backtest, through the C API.
void replay(const Day& d, const std::string& cfg, const std::string& params, std::vector<AresDecisionRecord>& recs,
            std::vector<AresAction>& acts) {
    void* tr = ares_trader_new(cfg.c_str(), 100.0, 1);
    void* ex = ares_xsim_new(cfg.c_str(), kSim);
    CHECK(tr != nullptr && ex != nullptr);
    CHECK(ares_trader_load_params(tr, params.c_str()) == ARES_OK);
    const std::int64_t ts0 = d.ts.front();
    ares_trader_set_origin(tr, ts0);
    const auto rel = [ts0](std::int64_t ts) { return static_cast<double>(ts - ts0) * 1e-9; };
    AresReport rep[64];
    AresAction out[16];
    AresDecisionRecord rec;
    std::vector<int32_t> side;
    std::vector<double> px, qty, bp, bq, ap, aq;
    std::size_t i = 0;
    while (i < d.ts.size()) {
        const std::int64_t ts = d.ts[i];
        const double t = rel(ts);
        ares_xsim_advance(ex, t);
        int n;
        while ((n = ares_xsim_deliver(ex, t, rep, 64)) > 0) {
            for (int k = 0; k < n; ++k)
                ares_trader_report(tr, rep[k].type, rep[k].order_id, rep[k].side, rep[k].px_usdt, rep[k].qty_btc,
                                   rep[k].fee_usdt);
            if (n < 64) break;
        }
        bool decide = false;
        const int kind = d.kind[i];
        if (kind == ares::kEvBookLevel || kind == ares::kEvBookClear) {
            bool replace = false;
            side.clear();
            px.clear();
            qty.clear();
            bp.clear();
            bq.clear();
            ap.clear();
            aq.clear();
            std::size_t j = i;
            for (; j < d.ts.size() && d.ts[j] == ts &&
                   (d.kind[j] == ares::kEvBookLevel || d.kind[j] == ares::kEvBookClear);
                 ++j) {
                if (d.kind[j] == ares::kEvBookClear) {
                    replace = true;
                    continue;
                }
                side.push_back(d.side[j]);
                px.push_back(d.px[j]);
                qty.push_back(d.qty[j]);
                (d.side[j] == 0 ? bp : ap).push_back(d.px[j]);
                (d.side[j] == 0 ? bq : aq).push_back(d.qty[j]);
            }
            ares_xsim_on_depth(ex, t, replace ? 1 : 0, side.data(), px.data(), qty.data(), static_cast<int>(px.size()));
            ares_trader_on_depth(tr, ts, replace ? 1 : 0, bp.data(), bq.data(), static_cast<int>(bp.size()), ap.data(),
                                 aq.data(), static_cast<int>(ap.size()));
            decide = true;
            i = j;
        } else if (kind == ares::kEvTrade) {
            ares_xsim_on_trade(ex, t, d.side[i], d.px[i], d.qty[i]);
            ares_trader_on_trade(tr, ts, d.px[i], d.qty[i], d.side[i]);
            ++i;
        } else if (kind == ares::kEvRegime) {
            double pi[4] = {0, 0, 0, 0};
            std::size_t j = i;
            for (; j < d.ts.size() && d.ts[j] == ts && d.kind[j] == ares::kEvRegime; ++j) pi[d.side[j]] = d.px[j];
            ares_trader_set_regime(tr, pi, 3, ares::normalized_entropy(pi, 3));
            decide = true;
            i = j;
        } else {
            ares_trader_set_health(tr, d.side[i]);
            decide = true;
            ++i;
        }
        int n_out = 0;
        if (decide && ares_trader_step(tr, ts, &rec, out, 16, &n_out) == 1) {
            recs.push_back(rec);
            for (int k = 0; k < n_out; ++k) {
                const AresAction& a = out[k];
                acts.push_back(a);
                if (a.type == ares::kActCancel)
                    ares_xsim_send_cancel(ex, t, a.order_id);
                else if (a.type == ares::kActPlace)
                    ares_xsim_send_limit(ex, t, a.order_id, a.side, a.px_usdt, a.qty_btc);
                else
                    ares_xsim_send_market(ex, t, a.order_id, a.side, a.qty_btc);
            }
        }
    }
    ares_trader_free(tr);
    ares_xsim_free(ex);
}

}  // namespace

TEST(trader_loop_reproduces_sim_run_decisions_exactly) {
    const Day d = walk(3000);
    const std::string cfg = config_text(0.0), params = params_text();
    std::vector<AresDecisionRecord> live_recs;
    std::vector<AresAction> live_acts;
    replay(d, cfg, params, live_recs, live_acts);

    std::vector<AresDecisionRecord> recs(20000);
    std::vector<AresAction> acts(20000);
    AresSimBuffers buf{};
    buf.decisions = recs.data();
    buf.decisions_cap = static_cast<int64_t>(recs.size());
    buf.actions = acts.data();
    buf.actions_cap = static_cast<int64_t>(acts.size());
    AresSimResult res{};
    const AresEvents ev = d.events();
    CHECK(ares_sim_run(&ev, cfg.c_str(), params.c_str(), kSim, &buf, &res) == ARES_OK);
    CHECK(res.n_fills > 0);  // the comparison covers fills, not just quotes
    CHECK(res.n_decisions_written == res.n_decisions);
    CHECK(res.n_actions_written == res.n_actions);
    CHECK(static_cast<int64_t>(live_recs.size()) == res.n_decisions);
    CHECK(static_cast<int64_t>(live_acts.size()) == res.n_actions);
    std::size_t bad = 0;
    for (std::size_t k = 0; k < live_recs.size() && k < static_cast<std::size_t>(res.n_decisions_written); ++k)
        bad += same(live_recs[k], recs[k]) ? 0 : 1;
    for (std::size_t k = 0; k < live_acts.size() && k < static_cast<std::size_t>(res.n_actions_written); ++k)
        bad += same(live_acts[k], acts[k]) ? 0 : 1;
    CHECK(bad == 0);
}

TEST(trader_assigns_ids_throttles_and_reports_orders) {
    const std::string cfg = config_text(0.0), params = params_text();
    void* tr = ares_trader_new(cfg.c_str(), 100.0, 1);
    CHECK(tr != nullptr);
    CHECK(ares_trader_load_params(tr, params.c_str()) == ARES_OK);
    const double bp[1] = {50000.00}, bq[1] = {1.0}, ap[1] = {50000.01}, aq[1] = {1.0};
    const int64_t t0 = 1'800'000'000'000'000'000;
    CHECK(ares_trader_on_depth(tr, t0, 1, bp, bq, 1, ap, aq, 1) == ARES_OK);
    const double calm[3] = {1.0, 0.0, 0.0};
    ares_trader_set_regime(tr, calm, 3, 0.0);
    AresDecisionRecord rec;
    AresAction out[8];
    int n = 0;
    CHECK(ares_trader_step(tr, t0, &rec, out, 8, &n) == 1);
    CHECK(rec.reason == ares::kReasonQuote);
    CHECK(n == 2 && out[0].type == ares::kActPlace && out[1].type == ares::kActPlace);
    CHECK(out[0].order_id == 1 && out[1].order_id == 2);
    CHECK(out[0].side == 1 && out[1].side == -1);
    // 50 ms later: inside the decision interval, skipped.
    CHECK(ares_trader_step(tr, t0 + 50'000'000, &rec, out, 8, &n) == 0 && n == 0);
    // The working orders are known, pending until acknowledged.
    AresOrderView views[4];
    CHECK(ares_trader_orders(tr, views, 4) == 2);
    CHECK(views[0].state == 0);
    ares_trader_report(tr, 0, 1, 1, 0, 0, 0);   // ack
    ares_trader_report(tr, 1, 2, -1, 0, 0, 0);  // reject
    CHECK(ares_trader_orders(tr, views, 4) == 1);
    CHECK(views[0].order_id == 1 && views[0].state == 1);
    // A fill updates the inventory.
    ares_trader_report(tr, 2, 1, 1, views[0].px_usdt, views[0].qty_btc, 0.0);
    AresPortfolio p;
    ares_trader_portfolio(tr, &p);
    CHECK_NEAR(p.inventory_btc, views[0].qty_btc, 1e-15);
    // A manual kill: cancel what rests and flatten with a market order.
    ares_trader_kill(tr, 1);
    CHECK(ares_trader_step(tr, t0 + 200'000'000, &rec, out, 8, &n) == 1);
    CHECK(rec.reason == ares::kReasonKilled && rec.market_side == -1 && rec.market_cause == ares::kMarketKill);
    bool market = false;
    for (int k = 0; k < n; ++k) market |= out[k].type == ares::kActMarket && out[k].order_id == 3;
    CHECK(market);
    double book[6];
    ares_trader_book(tr, book);
    CHECK(book[0] == 50000.00 && book[2] == 50000.01);
    // Errors: a too-small action buffer, NULL handles.
    ares_trader_resume(tr);
    CHECK(ares_trader_step(nullptr, t0, &rec, out, 8, &n) == ARES_ERR_NULL);
    CHECK(ares_trader_new("{", 100.0, 1) == nullptr);
    CHECK(ares_trader_new(cfg.c_str(), -1.0, 1) == nullptr);
    ares_trader_free(tr);
}
