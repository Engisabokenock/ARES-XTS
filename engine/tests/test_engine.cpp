// The Engine behind the C interface, driven through the C functions themselves.

#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "ares/capi.h"
#include "ares/config.hpp"
#include "ares/engine.hpp"
#include "ares/json.hpp"
#include "harness.hpp"

namespace {

struct Handle {
    void* h;
    explicit Handle(const std::string& config) : h(ares_engine_new(config.c_str())) {}
    ~Handle() { ares_engine_free(h); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

const std::string& config_json() {
    static const std::string s = ares_test::repo_file("config/base.json");
    return s;
}

const std::string& params_json() {
    static const std::string s = ares_test::repo_file("config/params/example.json");
    return s;
}

constexpr int64_t kSec = 1'000'000'000;
const double kCalm[3] = {1.0, 0.0, 0.0};

void two_sided_book(void* h, double bid = 50000.0, double ask = 50000.5) {
    ares_on_book(h, 0, bid, 1.0);
    ares_on_book(h, 0, bid - 1.0, 2.0);
    ares_on_book(h, 1, ask, 1.0);
    ares_on_book(h, 1, ask + 1.0, 2.0);
}

std::string last_error() {
    char buf[512];
    ares_last_error(buf, sizeof buf);
    return buf;
}

}  // namespace

TEST(capi_abi_and_bad_config) {
    CHECK(ares_abi_version() == ARES_ABI_VERSION);
    CHECK(ares_engine_new(nullptr) == nullptr);
    CHECK(ares_engine_new("{not json") == nullptr);
    CHECK(last_error().find("json") != std::string::npos);
    CHECK(ares_engine_new("{\"schema\": 1}") == nullptr);
    CHECK(last_error().find("symbol") != std::string::npos);
    // Every call on a NULL handle is a safe no-op or an error code, never a crash.
    AresDecision d;
    CHECK(ares_decide(nullptr, 0, &d) == ARES_ERR_NULL);
    CHECK(ares_load_params(nullptr, "{}") == ARES_ERR_NULL);
    ares_on_book(nullptr, 0, 1.0, 1.0);
    ares_kill(nullptr, 1);
}

TEST(capi_struct_layout_is_reported) {
    int64_t out[32];
    CHECK(ares_struct_layout(ARES_STRUCT_DECISION, out, 32) == 11);
    CHECK(out[0] == static_cast<int64_t>(sizeof(AresDecision)));
    CHECK(ares_struct_layout(ARES_STRUCT_PORTFOLIO, out, 32) == 12);
    CHECK(ares_struct_layout(ARES_STRUCT_QUOTE_IN, out, 32) == 24);
    CHECK(ares_struct_layout(ARES_STRUCT_FILL, out, 32) == 13);
    CHECK(ares_struct_layout(ARES_STRUCT_EQUITY_POINT, out, 32) == 6);
    CHECK(ares_struct_layout(ARES_STRUCT_SIM_BUFFERS, out, 32) == 9);
    CHECK(ares_struct_layout(ARES_STRUCT_SIM_RESULT, out, 32) == 25);
    CHECK(ares_struct_layout(ARES_STRUCT_DECISION_RECORD, out, 32) == 19);
    CHECK(ares_struct_layout(ARES_STRUCT_ACTION, out, 32) == 7);
    CHECK(ares_struct_layout(ARES_STRUCT_REPORT, out, 32) == 10);
    CHECK(ares_struct_layout(ARES_STRUCT_ORDER_VIEW, out, 32) == 7);
    CHECK(ares_struct_layout(99, out, 32) == -1);
    CHECK(ares_struct_layout(ARES_STRUCT_DECISION, out, 3) == -1);
}

TEST(engine_needs_params_before_quoting) {
    Handle e(config_json());
    CHECK(e.h != nullptr);
    two_sided_book(e.h);
    ares_set_regime(e.h, kCalm, 3, 0.0, 0);
    AresDecision d;
    CHECK(ares_decide(e.h, 1 * kSec, &d) == ARES_OK);
    CHECK(d.cancel_all == 1 && d.reason == ares::kReasonNoParams);
}

TEST(engine_params_reload_is_atomic) {
    Handle e(config_json());
    CHECK(ares_load_params(e.h, params_json().c_str()) == ARES_OK);
    CHECK(ares_load_params(e.h, "{\"schema\": 2}") == ARES_ERR_SCHEMA);
    const std::string refused = ares_test::repo_file("docs/contracts/params_live_refused/dsr_low.json");
    CHECK(ares_load_params(e.h, refused.c_str()) == ARES_ERR_VALIDATION);
    CHECK(last_error().find("dsr") != std::string::npos);
    std::string other_symbol = params_json();
    other_symbol.replace(other_symbol.find("BTCUSDT"), 7, "ETHUSDT");
    CHECK(ares_load_params(e.h, other_symbol.c_str()) == ARES_ERR_SYMBOL);
    // The original parameters are still in force: the engine quotes.
    two_sided_book(e.h);
    ares_set_regime(e.h, kCalm, 3, 0.0, 0);
    AresDecision d;
    ares_decide(e.h, 1 * kSec, &d);
    CHECK(d.reason == ares::kReasonQuote);
}

TEST(engine_quotes_around_the_book) {
    Handle e(config_json());
    ares_load_params(e.h, params_json().c_str());
    two_sided_book(e.h);
    ares_set_regime(e.h, kCalm, 3, 0.0, 0);
    AresDecision d;
    CHECK(ares_decide(e.h, 1 * kSec, &d) == ARES_OK);
    CHECK(d.reason == ares::kReasonQuote && d.cancel_all == 0);
    CHECK(d.bid_qty_btc > 0.0 && d.ask_qty_btc > 0.0);
    CHECK(d.bid_px_usdt < 50000.5 && d.ask_px_usdt > 50000.0);  // post-only
    CHECK(d.bid_px_usdt < d.ask_px_usdt);
}

TEST(engine_pulls_on_liquidation_stale_and_red_health) {
    Handle e(config_json());
    ares_load_params(e.h, params_json().c_str());
    two_sided_book(e.h);
    const double liq[3] = {0.1, 0.1, 0.8};
    ares_set_regime(e.h, liq, 3, 0.8, 0);
    AresDecision d;
    ares_decide(e.h, 1 * kSec, &d);
    CHECK(d.cancel_all == 1 && d.reason == ares::kReasonPulled);
    ares_set_regime(e.h, kCalm, 3, 0.0, 0);
    ares_decide(e.h, 2 * kSec, &d);
    CHECK(d.reason == ares::kReasonQuote);
    ares_decide(e.h, 20 * kSec, &d);  // no book or regime update for 18 s > stale_s
    CHECK(d.cancel_all == 1 && d.reason == ares::kReasonPulled);
    two_sided_book(e.h);
    ares_set_regime(e.h, kCalm, 3, 0.0, 2);  // health red
    ares_decide(e.h, 21 * kSec, &d);
    CHECK(d.cancel_all == 1 && d.reason == ares::kReasonHealthRed);
}

TEST(engine_amber_health_widens_and_shrinks) {
    Handle green(config_json()), amber(config_json());
    AresDecision g, a;
    for (auto* x : {&green, &amber}) {
        ares_load_params(x->h, params_json().c_str());
        two_sided_book(x->h, 50000.0, 50100.0);
    }
    ares_set_regime(green.h, kCalm, 3, 0.0, 0);
    ares_set_regime(amber.h, kCalm, 3, 0.0, 1);
    ares_decide(green.h, 1 * kSec, &g);
    ares_decide(amber.h, 1 * kSec, &a);
    CHECK(a.reason == ares::kReasonQuote);
    CHECK(a.ask_px_usdt - a.bid_px_usdt > g.ask_px_usdt - g.bid_px_usdt);
    CHECK(a.bid_qty_btc < g.bid_qty_btc);
}

TEST(engine_fills_portfolio_kill_and_resume) {
    Handle e(config_json());
    ares_load_params(e.h, params_json().c_str());
    two_sided_book(e.h);
    ares_set_regime(e.h, kCalm, 3, 0.0, 0);
    AresDecision d;
    ares_decide(e.h, 1 * kSec, &d);
    ares_on_fill(e.h, 0.004, 50000.0, 0.15);
    AresPortfolio p;
    ares_portfolio(e.h, &p);
    CHECK_NEAR(p.inventory_btc, 0.004, 1e-12);
    CHECK_NEAR(p.fees_usdt, 0.15, 1e-12);
    CHECK_NEAR(p.cash_usdt, 1000.0 - 200.0 - 0.15, 1e-9);
    // Long inventory: the bid is capped so q_max (0.01 BTC) cannot be breached.
    ares_decide(e.h, 2 * kSec, &d);
    CHECK(d.bid_qty_btc <= 0.01 - 0.004 + 1e-12);
    ares_kill(e.h, ares::kKillManual);
    ares_decide(e.h, 3 * kSec, &d);
    CHECK(d.cancel_all == 1 && d.reason == ares::kReasonKilled);
    ares_portfolio(e.h, &p);
    CHECK(p.risk_state == 2 && p.kill_reason == ares::kKillManual);
    ares_resume(e.h);
    two_sided_book(e.h);
    ares_set_regime(e.h, kCalm, 3, 0.0, 0);
    ares_decide(e.h, 4 * kSec, &d);
    CHECK(d.reason == ares::kReasonQuote);
}

TEST(engine_rejects_malformed_regime_vector) {
    Handle e(config_json());
    ares_load_params(e.h, params_json().c_str());
    two_sided_book(e.h);
    const double bad[3] = {0.5, 0.5, 0.5};
    ares_set_regime(e.h, bad, 3, 0.0, 0);    // ignored: does not sum to 1
    ares_set_regime(e.h, kCalm, 2, 0.0, 0);  // ignored: wrong length
    AresDecision d;
    ares_decide(e.h, 1 * kSec, &d);
    CHECK(d.reason == ares::kReasonPulled);  // no valid regime has arrived: stale
}

TEST(capi_sim_run_status_codes) {
    AresEvents ev;
    std::memset(&ev, 0, sizeof ev);
    AresSimResult r;
    const std::string cfg = ares_test::repo_file("config/base.json");
    const std::string params = ares_test::repo_file("config/params/example.json");
    const std::string sim = ares_test::repo_file("config/sim.json");
    CHECK(ares_sim_run(nullptr, cfg.c_str(), params.c_str(), sim.c_str(), nullptr, &r) == ARES_ERR_NULL);
    CHECK(ares_sim_run(&ev, "{", params.c_str(), sim.c_str(), nullptr, &r) == ARES_ERR_JSON);
    CHECK(r.status == ARES_ERR_JSON);
    CHECK(ares_sim_run(&ev, cfg.c_str(), params.c_str(), "{\"schema\": 1}", nullptr, &r) == ARES_ERR_SCHEMA);
    // An empty day runs and does nothing.
    CHECK(ares_sim_run(&ev, cfg.c_str(), params.c_str(), sim.c_str(), nullptr, &r) == ARES_OK);
    CHECK(r.status == ARES_OK && r.n_fills == 0 && r.pnl_usdt == 0.0);
    // Columns missing for a non-empty run.
    ev.n = 3;
    CHECK(ares_sim_run(&ev, cfg.c_str(), params.c_str(), sim.c_str(), nullptr, &r) == ARES_ERR_NULL);
}

namespace {

ares::Engine make_engine() { return ares::Engine(ares::parse_config(ares::json::parse(config_json()))); }

void depth(ares::Engine& e, int64_t ts_ns, bool replace, std::initializer_list<ares::Level> bids,
           std::initializer_list<ares::Level> asks) {
    std::vector<double> bp, bq, ap, aq;
    for (const auto& l : bids) bp.push_back(l.price), bq.push_back(l.qty);
    for (const auto& l : asks) ap.push_back(l.price), aq.push_back(l.qty);
    e.on_depth(ts_ns, replace, bp.data(), bq.data(), static_cast<int>(bp.size()), ap.data(), aq.data(),
               static_cast<int>(ap.size()));
}

}  // namespace

TEST(engine_on_depth_updates_features_per_event) {
    auto e = make_engine();
    depth(e, 0, true, {{50000.0, 1.0}}, {{50000.5, 1.0}});
    CHECK(!e.features().ready);
    // Flow that comes and goes between two decisions is still seen, event by event.
    depth(e, 1 * kSec / 10, false, {{50000.0, 3.0}}, {});
    CHECK(e.features().ready && e.features().ofi > 0.0);
    depth(e, 2 * kSec / 10, false, {{50000.0, 1.0}}, {});
    CHECK(e.features().ofi < 0.0);
    const double ofi = e.features().ofi;
    // decide() with no book change since does not re-feed the same state.
    ares::Decision d;
    e.decide(3 * kSec / 10, d);
    CHECK(e.features().ofi == ofi);
}

TEST(engine_resync_does_not_create_flow) {
    auto e = make_engine();
    depth(e, 0, true, {{50000.0, 1.0}, {49999.0, 1.0}}, {{50000.5, 1.0}, {50001.0, 1.0}});
    depth(e, 1 * kSec / 10, false, {{50000.0, 2.0}}, {});
    CHECK(e.features().ready);
    // A snapshot after a gap: the book moved 100 USDT and every quantity changed.
    depth(e, 60 * kSec, true, {{50100.0, 40.0}, {50099.0, 30.0}}, {{50100.5, 9.0}, {50101.0, 8.0}});
    CHECK(!e.features().ready);
    depth(e, 60 * kSec + kSec / 10, false, {}, {{50100.5, 10.0}});
    CHECK(e.features().ready);
    CHECK(e.features().ofi < 0.0 && e.features().ofi > -1.0);  // only the 1 BTC added to the ask
    // The single-level path: on_clear starts a resync, so decide() does not diff across it.
    e.on_clear(0);
    e.on_clear(1);
    e.on_book(0, 40000.0, 100.0);
    e.on_book(1, 40000.5, 100.0);
    ares::Decision d;
    e.decide(61 * kSec, d);
    CHECK(!e.features().ready);
}

TEST(capi_on_depth_checks_its_arguments) {
    Handle e(config_json());
    const double px[1] = {50000.0}, qty[1] = {1.0}, apx[1] = {50000.5};
    CHECK(ares_on_depth(nullptr, 0, 1, px, qty, 1, apx, qty, 1) == ARES_ERR_NULL);
    CHECK(ares_on_depth(e.h, 0, 1, nullptr, qty, 1, apx, qty, 1) == ARES_ERR_NULL);
    CHECK(ares_on_depth(e.h, 0, 1, px, qty, -1, apx, qty, 1) == ARES_ERR_VALIDATION);
    CHECK(ares_on_depth(e.h, 0, 1, nullptr, nullptr, 0, nullptr, nullptr, 0) == ARES_OK);
    CHECK(ares_on_depth(e.h, 0, 1, px, qty, 1, apx, qty, 1) == ARES_OK);
    ares_load_params(e.h, params_json().c_str());
    ares_set_regime(e.h, kCalm, 3, 0.0, 0);
    AresDecision d;
    ares_decide(e.h, 1 * kSec, &d);
    CHECK(d.reason == ares::kReasonQuote);
}
