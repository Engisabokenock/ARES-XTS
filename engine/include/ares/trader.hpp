#pragma once
// Trader: the engine, the quote manager and the pre-trade risk check, i.e. the
// whole path from market data and order reports to the orders sent. The
// backtest (ares/simulator.hpp, run_backtest) and the live loop (through the C
// interface, ares_trader_*) both drive this one class, so a live decision is
// made by exactly the code that made it in the backtest. Nothing here knows
// whether the orders go to the simulated exchange or to the gateway.
//
// Time: the quote manager and the order-rate window work in seconds since the
// origin (set_origin, normally the first market event); an absolute epoch in a
// double resolves only about 240 ns. Both drivers use the same origin and the
// same arithmetic, so their decisions agree bit for bit.
//
// Order ids are assigned here, 1, 2, 3, ... in the order orders are sent.

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "ares/config.hpp"
#include "ares/engine.hpp"
#include "ares/params.hpp"
#include "ares/quote_manager.hpp"

namespace ares {

struct TraderOptions {
    double decision_interval_s = 0.0;  // decisions closer together than this are skipped
    bool flatten_on_kill = true;       // send the engine's market orders (kill switch, cap breach)
};

enum ActionType : int { kActCancel = 0, kActPlace = 1, kActMarket = 2 };

struct Action {
    std::int64_t order_id = 0;
    int type = kActCancel;
    Side side = Side::Buy;
    double px_usdt = 0.0;  // 0 for a cancel or a market order
    double qty_btc = 0.0;  // 0 for a cancel
};

// One decision as made: what the engine wanted and what was sent.
struct StepRecord {
    std::int64_t ts_ns = 0;
    Decision decision;
    int plan_flags = 0;  // QuotePlanFlag bits
    int n_cancels = 0;
    int n_places = 0;
    int n_market = 0;
    int n_risk_rejected = 0;  // places refused by the pre-trade check (order rate, limits)
    int risk_state = 0;       // 0 ok, 1 pulled, 2 killed, after the decision
};

class Trader {
public:
    Trader(const EngineConfig& cfg, TraderOptions opt) : cfg_(cfg), opt_(opt), eng_(cfg), qm_(qm_config(cfg, 0.0)) {}

    int load_params(const Params& p, std::string* why = nullptr) {
        const int st = eng_.load_params(p, why);
        if (st == kOk) qm_.set_config(qm_config(cfg_, p.q_max_btc));
        return st;
    }

    void set_origin(std::int64_t ts0_ns) {
        ts0_ = ts0_ns;
        has_origin_ = true;
    }
    bool has_origin() const { return has_origin_; }
    std::int64_t origin() const { return ts0_; }
    double rel(std::int64_t ts_ns) const { return static_cast<double>(ts_ns - ts0_) * 1e-9; }

    // ---- market data and model inputs
    void on_depth(std::int64_t ts_ns, bool replace, const double* bid_px, const double* bid_qty, int n_bid,
                  const double* ask_px, const double* ask_qty, int n_ask) {
        origin_from(ts_ns);
        eng_.on_depth(ts_ns, replace, bid_px, bid_qty, n_bid, ask_px, ask_qty, n_ask);
        last_depth_t_ = rel(ts_ns);
    }
    void on_trade(std::int64_t ts_ns, double px, double qty, int aggressor) {
        origin_from(ts_ns);
        eng_.on_trade(ts_ns, px, qty, aggressor);
    }
    // The vector is sent with the current health level, as the backtest does.
    void set_regime(const double* pi, int n, double entropy) { eng_.set_regime(pi, n, entropy, health_); }
    void set_health(int health) {
        health_ = health;
        eng_.set_health(health);
    }
    int health() const { return health_; }

    // ---- order reports (from the exchange, or the gateway)
    void on_ack(std::int64_t id) { qm_.on_ack(id); }
    void on_reject(std::int64_t id) { qm_.on_reject(id); }
    // qty_btc > 0; side is the order's side.
    void on_fill(std::int64_t id, Side side, double px, double qty_btc, double fee_usdt) {
        qm_.on_fill(id, qty_btc);
        eng_.on_fill(side == Side::Buy ? qty_btc : -qty_btc, px, fee_usdt);
    }
    void on_cancelled(std::int64_t id) { qm_.on_cancelled(id); }
    void on_cancel_reject(std::int64_t id) { qm_.on_cancel_reject(id); }
    void on_market_done() { qm_.on_market_done(); }

    void kill(int reason) { eng_.kill(reason); }
    void resume() { eng_.resume(); }

    // One decision at ts_ns if the decision interval allows it (returns false otherwise).
    // Fills `actions` with the cancels, places and market order to send, in that order.
    bool step(std::int64_t ts_ns, StepRecord& rec, std::vector<Action>& actions) {
        actions.clear();
        origin_from(ts_ns);
        const double t = rel(ts_ns);
        if (!(t - last_decision_t_ >= opt_.decision_interval_s - 1e-12)) return false;
        last_decision_t_ = t;
        rec = StepRecord{};
        rec.ts_ns = ts_ns;
        eng_.decide(ts_ns, rec.decision);
        const Decision& d = rec.decision;
        const Level bb = eng_.book().best_bid(), ba = eng_.book().best_ask();
        const double q_known = eng_.portfolio().inventory_btc;
        qm_.plan(d, t, last_depth_t_, bb.price, ba.price, q_known, plan_);
        rec.plan_flags = plan_.flags;
        for (const std::int64_t id : plan_.cancels) {
            qm_.on_cancel_sent(id);
            actions.push_back(Action{id, kActCancel, Side::Buy, 0.0, 0.0});
            ++rec.n_cancels;
        }
        for (const PlaceRequest& r : plan_.places) {
            if (eng_.risk().check_order(t, r.side, r.px, r.qty, q_known) == Verdict::Reject) {
                ++rec.n_risk_rejected;
                continue;
            }
            const std::int64_t id = next_id_++;
            qm_.on_sent(id, r);
            actions.push_back(Action{id, kActPlace, r.side, r.px, r.qty});
            ++rec.n_places;
        }
        if (plan_.market && opt_.flatten_on_kill) {
            const std::int64_t id = next_id_++;
            qm_.on_market_sent();
            actions.push_back(Action{id, kActMarket, plan_.market_side, 0.0, plan_.market_qty_btc});
            ++rec.n_market;
        }
        rec.risk_state = static_cast<int>(eng_.risk().state());
        ++n_decisions_;
        return true;
    }

    Engine& engine() { return eng_; }
    const Engine& engine() const { return eng_; }
    const QuoteManager& quote_manager() const { return qm_; }
    const TraderOptions& options() const { return opt_; }
    std::int64_t decisions() const { return n_decisions_; }
    std::int64_t next_order_id() const { return next_id_; }

private:
    static QuoteManagerConfig qm_config(const EngineConfig& cfg, double q_max) {
        QuoteManagerConfig qc;
        qc.tick_usdt = cfg.tick_usdt;
        qc.lot_btc = cfg.lot_btc;
        qc.min_notional_usdt = cfg.min_notional_usdt;
        qc.maker_fee_rate = cfg.maker_fee_rate;
        qc.q_max_btc = q_max;
        qc.replace_tolerance_ticks = cfg.replace_tolerance_ticks;
        qc.stale_s = cfg.stale_s;
        return qc;
    }

    void origin_from(std::int64_t ts_ns) {
        if (!has_origin_) set_origin(ts_ns);
    }

    EngineConfig cfg_;
    TraderOptions opt_;
    Engine eng_;
    QuoteManager qm_;
    QuotePlan plan_;
    int health_ = kHealthGreen;
    bool has_origin_ = false;
    std::int64_t ts0_ = 0;
    std::int64_t next_id_ = 1;
    std::int64_t n_decisions_ = 0;
    double last_decision_t_ = -std::numeric_limits<double>::infinity();
    double last_depth_t_ = -std::numeric_limits<double>::infinity();
};

}  // namespace ares
