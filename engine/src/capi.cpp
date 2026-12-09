// Implementation of the C interface (ares/capi.h). Every entry point catches
// all exceptions: nothing propagates into Python.

#include "ares/capi.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <vector>

#include "ares/config.hpp"
#include "ares/engine.hpp"
#include "ares/features.hpp"
#include "ares/hmm.hpp"
#include "ares/json.hpp"
#include "ares/orderbook.hpp"
#include "ares/params.hpp"
#include "ares/quoting.hpp"
#include "ares/simulator.hpp"
#include "ares/trader.hpp"
#include "ares/unwind.hpp"

static_assert(ARES_MAX_REGIMES == ares::kMaxRegimes, "capi.h and quoting.hpp disagree on the regime count");

namespace {

thread_local std::string g_last_error;

int fail(int status, const std::string& message) {
    g_last_error = message;
    return status;
}

template <class F>
int guarded(F&& f) {
    try {
        g_last_error.clear();
        return f();
    } catch (const ares::json::Error& e) {
        return fail(ARES_ERR_JSON, e.what());
    } catch (const ares::ConfigError& e) {
        return fail(ARES_ERR_SCHEMA, e.what());
    } catch (const ares::SimError& e) {
        return fail(e.status(), e.what());
    } catch (const std::exception& e) {
        return fail(ARES_ERR_INTERNAL, e.what());
    } catch (...) {
        return fail(ARES_ERR_INTERNAL, "unknown error");
    }
}

ares::Engine* engine(void* h) { return static_cast<ares::Engine*>(h); }
ares::Trader* trader(void* h) { return static_cast<ares::Trader*>(h); }

struct XSimHandle {
    ares::ExchangeSim ex;
    std::vector<ares::DepthLevel> levels;
    XSimHandle(const ares::SimConfig& sc, const ares::EngineConfig& cfg)
        : ex(sc, cfg.maker_fee_rate, cfg.taker_fee_rate, cfg.start_cash_usdt) {}
};
XSimHandle* xsim(void* h) { return static_cast<XSimHandle*>(h); }

ares::Side side_of(int s) { return s > 0 ? ares::Side::Buy : ares::Side::Sell; }
int side_int(ares::Side s) { return s == ares::Side::Buy ? 1 : -1; }

void write_decision(const ares::Decision& d, AresDecision* out) {
    out->bid_px_usdt = d.bid_px_usdt;
    out->bid_qty_btc = d.bid_qty_btc;
    out->ask_px_usdt = d.ask_px_usdt;
    out->ask_qty_btc = d.ask_qty_btc;
    out->market_qty_btc = d.market_qty_btc;
    out->cancel_all = d.cancel_all;
    out->market_side = d.market_side;
    out->reason = d.reason;
    out->quote_flags = d.quote_flags;
    out->market_cause = d.market_cause;
}

void write_record(const ares::StepRecord& r, AresDecisionRecord* o) {
    const ares::Decision& d = r.decision;
    o->ts_ns = r.ts_ns;
    o->bid_px_usdt = d.bid_px_usdt;
    o->bid_qty_btc = d.bid_qty_btc;
    o->ask_px_usdt = d.ask_px_usdt;
    o->ask_qty_btc = d.ask_qty_btc;
    o->market_qty_btc = d.market_qty_btc;
    o->reason = d.reason;
    o->quote_flags = d.quote_flags;
    o->plan_flags = r.plan_flags;
    o->market_side = d.market_side;
    o->market_cause = d.market_cause;
    o->cancel_all = d.cancel_all;
    o->n_cancels = r.n_cancels;
    o->n_places = r.n_places;
    o->n_market = r.n_market;
    o->n_risk_rejected = r.n_risk_rejected;
    o->risk_state = r.risk_state;
    o->reserved = 0;
}

void write_action(std::int64_t ts_ns, const ares::Action& a, AresAction* o) {
    o->ts_ns = ts_ns;
    o->order_id = a.order_id;
    o->px_usdt = a.px_usdt;
    o->qty_btc = a.qty_btc;
    o->type = a.type;
    o->side = a.type == ares::kActCancel ? 0 : side_int(a.side);
}

void write_portfolio(const ares::PortfolioView& v, AresPortfolio* out) {
    out->inventory_btc = v.inventory_btc;
    out->cash_usdt = v.cash_usdt;
    out->avg_entry_usdt = v.avg_entry_usdt;
    out->realized_pnl_usdt = v.realized_pnl_usdt;
    out->unrealized_pnl_usdt = v.unrealized_pnl_usdt;
    out->fees_usdt = v.fees_usdt;
    out->equity_usdt = v.equity_usdt;
    out->peak_equity_usdt = v.peak_equity_usdt;
    out->drawdown = v.drawdown;
    out->risk_state = v.risk_state;
    out->kill_reason = v.kill_reason;
}

struct FeatureHandle {
    ares::OrderBook book;
    ares::FeatureEngine fe;
    explicit FeatureHandle(ares::FeatureConfig cfg) : fe(cfg) {}
};

template <class S>
int write_layout(int64_t* out, int n, std::initializer_list<std::size_t> offsets) {
    const int need = static_cast<int>(offsets.size()) + 1;
    if (out == nullptr || n < need) return -1;
    out[0] = static_cast<int64_t>(sizeof(S));
    int i = 1;
    for (std::size_t off : offsets) out[i++] = static_cast<int64_t>(off);
    return need;
}

}  // namespace

extern "C" {

int ares_abi_version(void) { return ARES_ABI_VERSION; }

int ares_last_error(char* buf, int len) {
    const int n = static_cast<int>(g_last_error.size());
    if (buf != nullptr && len > 0) {
        const int copy = n < len - 1 ? n : len - 1;
        std::memcpy(buf, g_last_error.data(), static_cast<std::size_t>(copy));
        buf[copy] = '\0';
    }
    return n;
}

#define ARES_OFF(S, f) offsetof(S, f)

int ares_struct_layout(int which, int64_t* out, int n) {
    switch (which) {
        case ARES_STRUCT_DECISION:
            return write_layout<AresDecision>(
                out, n,
                {ARES_OFF(AresDecision, bid_px_usdt), ARES_OFF(AresDecision, bid_qty_btc),
                 ARES_OFF(AresDecision, ask_px_usdt), ARES_OFF(AresDecision, ask_qty_btc),
                 ARES_OFF(AresDecision, market_qty_btc), ARES_OFF(AresDecision, cancel_all),
                 ARES_OFF(AresDecision, market_side), ARES_OFF(AresDecision, reason),
                 ARES_OFF(AresDecision, quote_flags), ARES_OFF(AresDecision, market_cause)});
        case ARES_STRUCT_PORTFOLIO:
            return write_layout<AresPortfolio>(
                out, n,
                {ARES_OFF(AresPortfolio, inventory_btc), ARES_OFF(AresPortfolio, cash_usdt),
                 ARES_OFF(AresPortfolio, avg_entry_usdt), ARES_OFF(AresPortfolio, realized_pnl_usdt),
                 ARES_OFF(AresPortfolio, unrealized_pnl_usdt), ARES_OFF(AresPortfolio, fees_usdt),
                 ARES_OFF(AresPortfolio, equity_usdt), ARES_OFF(AresPortfolio, peak_equity_usdt),
                 ARES_OFF(AresPortfolio, drawdown), ARES_OFF(AresPortfolio, risk_state),
                 ARES_OFF(AresPortfolio, kill_reason)});
        case ARES_STRUCT_EVENTS:
            return write_layout<AresEvents>(
                out, n,
                {ARES_OFF(AresEvents, n), ARES_OFF(AresEvents, ts_ns), ARES_OFF(AresEvents, kind),
                 ARES_OFF(AresEvents, side), ARES_OFF(AresEvents, px_usdt), ARES_OFF(AresEvents, qty_btc)});
        case ARES_STRUCT_SIM_RESULT:
            return write_layout<AresSimResult>(out, n,
                                               {ARES_OFF(AresSimResult, pnl_usdt),
                                                ARES_OFF(AresSimResult, fees_usdt),
                                                ARES_OFF(AresSimResult, max_drawdown),
                                                ARES_OFF(AresSimResult, final_inventory_btc),
                                                ARES_OFF(AresSimResult, final_cash_usdt),
                                                ARES_OFF(AresSimResult, final_mid_usdt),
                                                ARES_OFF(AresSimResult, volume_btc),
                                                ARES_OFF(AresSimResult, max_abs_inventory_btc),
                                                ARES_OFF(AresSimResult, n_fills),
                                                ARES_OFF(AresSimResult, n_maker_fills),
                                                ARES_OFF(AresSimResult, n_taker_fills),
                                                ARES_OFF(AresSimResult, n_orders),
                                                ARES_OFF(AresSimResult, n_cancels),
                                                ARES_OFF(AresSimResult, n_post_only_rejects),
                                                ARES_OFF(AresSimResult, n_rate_limited),
                                                ARES_OFF(AresSimResult, n_decisions),
                                                ARES_OFF(AresSimResult, n_events),
                                                ARES_OFF(AresSimResult, n_fills_written),
                                                ARES_OFF(AresSimResult, n_equity_written),
                                                ARES_OFF(AresSimResult, n_actions),
                                                ARES_OFF(AresSimResult, n_decisions_written),
                                                ARES_OFF(AresSimResult, n_actions_written),
                                                ARES_OFF(AresSimResult, killed),
                                                ARES_OFF(AresSimResult, status)});
        case ARES_STRUCT_FILL:
            return write_layout<AresFill>(
                out, n,
                {ARES_OFF(AresFill, ts_ns), ARES_OFF(AresFill, order_id), ARES_OFF(AresFill, px_usdt),
                 ARES_OFF(AresFill, qty_btc), ARES_OFF(AresFill, fee_usdt), ARES_OFF(AresFill, mid_usdt),
                 ARES_OFF(AresFill, limit_px_usdt), ARES_OFF(AresFill, queue_ahead_btc), ARES_OFF(AresFill, side),
                 ARES_OFF(AresFill, liquidity), ARES_OFF(AresFill, cause), ARES_OFF(AresFill, regime)});
        case ARES_STRUCT_EQUITY_POINT:
            return write_layout<AresEquityPoint>(
                out, n,
                {ARES_OFF(AresEquityPoint, ts_ns), ARES_OFF(AresEquityPoint, equity_usdt),
                 ARES_OFF(AresEquityPoint, cash_usdt), ARES_OFF(AresEquityPoint, inventory_btc),
                 ARES_OFF(AresEquityPoint, mid_usdt)});
        case ARES_STRUCT_SIM_BUFFERS:
            return write_layout<AresSimBuffers>(
                out, n,
                {ARES_OFF(AresSimBuffers, fills), ARES_OFF(AresSimBuffers, fills_cap), ARES_OFF(AresSimBuffers, equity),
                 ARES_OFF(AresSimBuffers, equity_cap), ARES_OFF(AresSimBuffers, decisions),
                 ARES_OFF(AresSimBuffers, decisions_cap), ARES_OFF(AresSimBuffers, actions),
                 ARES_OFF(AresSimBuffers, actions_cap)});
        case ARES_STRUCT_DECISION_RECORD:
            return write_layout<AresDecisionRecord>(
                out, n,
                {ARES_OFF(AresDecisionRecord, ts_ns), ARES_OFF(AresDecisionRecord, bid_px_usdt),
                 ARES_OFF(AresDecisionRecord, bid_qty_btc), ARES_OFF(AresDecisionRecord, ask_px_usdt),
                 ARES_OFF(AresDecisionRecord, ask_qty_btc), ARES_OFF(AresDecisionRecord, market_qty_btc),
                 ARES_OFF(AresDecisionRecord, reason), ARES_OFF(AresDecisionRecord, quote_flags),
                 ARES_OFF(AresDecisionRecord, plan_flags), ARES_OFF(AresDecisionRecord, market_side),
                 ARES_OFF(AresDecisionRecord, market_cause), ARES_OFF(AresDecisionRecord, cancel_all),
                 ARES_OFF(AresDecisionRecord, n_cancels), ARES_OFF(AresDecisionRecord, n_places),
                 ARES_OFF(AresDecisionRecord, n_market), ARES_OFF(AresDecisionRecord, n_risk_rejected),
                 ARES_OFF(AresDecisionRecord, risk_state), ARES_OFF(AresDecisionRecord, reserved)});
        case ARES_STRUCT_ACTION:
            return write_layout<AresAction>(
                out, n,
                {ARES_OFF(AresAction, ts_ns), ARES_OFF(AresAction, order_id), ARES_OFF(AresAction, px_usdt),
                 ARES_OFF(AresAction, qty_btc), ARES_OFF(AresAction, type), ARES_OFF(AresAction, side)});
        case ARES_STRUCT_REPORT:
            return write_layout<AresReport>(
                out, n,
                {ARES_OFF(AresReport, t_s), ARES_OFF(AresReport, order_id), ARES_OFF(AresReport, px_usdt),
                 ARES_OFF(AresReport, qty_btc), ARES_OFF(AresReport, fee_usdt), ARES_OFF(AresReport, type),
                 ARES_OFF(AresReport, side), ARES_OFF(AresReport, reject), ARES_OFF(AresReport, reserved)});
        case ARES_STRUCT_ORDER_VIEW:
            return write_layout<AresOrderView>(
                out, n,
                {ARES_OFF(AresOrderView, order_id), ARES_OFF(AresOrderView, px_usdt), ARES_OFF(AresOrderView, qty_btc),
                 ARES_OFF(AresOrderView, remaining_btc), ARES_OFF(AresOrderView, side),
                 ARES_OFF(AresOrderView, state)});
        case ARES_STRUCT_QUOTE_IN:
            return write_layout<AresQuoteIn>(out, n,
                                             {ARES_OFF(AresQuoteIn, s),
                                              ARES_OFF(AresQuoteIn, q),
                                              ARES_OFF(AresQuoteIn, sigma_live),
                                              ARES_OFF(AresQuoteIn, best_bid),
                                              ARES_OFF(AresQuoteIn, best_ask),
                                              ARES_OFF(AresQuoteIn, pi),
                                              ARES_OFF(AresQuoteIn, sigma_bps),
                                              ARES_OFF(AresQuoteIn, k),
                                              ARES_OFF(AresQuoteIn, alpha),
                                              ARES_OFF(AresQuoteIn, gamma),
                                              ARES_OFF(AresQuoteIn, tau_s),
                                              ARES_OFF(AresQuoteIn, tick),
                                              ARES_OFF(AresQuoteIn, lot),
                                              ARES_OFF(AresQuoteIn, base_size),
                                              ARES_OFF(AresQuoteIn, q_max),
                                              ARES_OFF(AresQuoteIn, maker_fee),
                                              ARES_OFF(AresQuoteIn, pull_threshold),
                                              ARES_OFF(AresQuoteIn, c_entropy_spread),
                                              ARES_OFF(AresQuoteIn, c_entropy_size),
                                              ARES_OFF(AresQuoteIn, c_alpha),
                                              ARES_OFF(AresQuoteIn, spread_multiplier),
                                              ARES_OFF(AresQuoteIn, size_multiplier),
                                              ARES_OFF(AresQuoteIn, n_states)});
        case ARES_STRUCT_QUOTE_OUT:
            return write_layout<AresQuoteOut>(
                out, n,
                {ARES_OFF(AresQuoteOut, bid), ARES_OFF(AresQuoteOut, ask), ARES_OFF(AresQuoteOut, bid_size),
                 ARES_OFF(AresQuoteOut, ask_size), ARES_OFF(AresQuoteOut, reservation),
                 ARES_OFF(AresQuoteOut, total_spread), ARES_OFF(AresQuoteOut, sigma), ARES_OFF(AresQuoteOut, k_eff),
                 ARES_OFF(AresQuoteOut, entropy), ARES_OFF(AresQuoteOut, bid_on), ARES_OFF(AresQuoteOut, ask_on),
                 ARES_OFF(AresQuoteOut, reason)});
        default:
            return -1;
    }
}

void* ares_engine_new(const char* config_json) {
    if (config_json == nullptr) {
        fail(ARES_ERR_NULL, "config_json is NULL");
        return nullptr;
    }
    void* out = nullptr;
    const int st = guarded([&] {
        const ares::EngineConfig cfg = ares::parse_config(ares::json::parse(config_json));
        out = new ares::Engine(cfg);
        return ARES_OK;
    });
    return st == ARES_OK ? out : nullptr;
}

void ares_engine_free(void* h) { delete engine(h); }

int ares_load_params(void* h, const char* params_json) {
    if (h == nullptr || params_json == nullptr) return fail(ARES_ERR_NULL, "NULL argument");
    return guarded([&] {
        const ares::Params p = ares::parse_params(ares::json::parse(params_json));
        std::string why;
        const int st = engine(h)->load_params(p, &why);
        return st == ARES_OK ? st : fail(st, why);
    });
}

int ares_on_depth(void* h, int64_t ts_ns, int replace, const double* bid_px, const double* bid_qty, int n_bid,
                  const double* ask_px, const double* ask_qty, int n_ask) {
    if (h == nullptr || (n_bid > 0 && (bid_px == nullptr || bid_qty == nullptr)) ||
        (n_ask > 0 && (ask_px == nullptr || ask_qty == nullptr)))
        return fail(ARES_ERR_NULL, "NULL argument");
    if (n_bid < 0 || n_ask < 0) return fail(ARES_ERR_VALIDATION, "negative level count");
    return guarded([&] {
        engine(h)->on_depth(ts_ns, replace != 0, bid_px, bid_qty, n_bid, ask_px, ask_qty, n_ask);
        return ARES_OK;
    });
}

void ares_on_book(void* h, int side, double px_usdt, double qty_btc) {
    if (h == nullptr) return;
    guarded([&] {
        engine(h)->on_book(side, px_usdt, qty_btc);
        return ARES_OK;
    });
}

void ares_on_clear(void* h, int side) {
    if (h == nullptr) return;
    guarded([&] {
        engine(h)->on_clear(side);
        return ARES_OK;
    });
}

void ares_on_trade(void* h, int64_t ts_ns, double px_usdt, double qty_btc, int aggressor) {
    if (h == nullptr) return;
    guarded([&] {
        engine(h)->on_trade(ts_ns, px_usdt, qty_btc, aggressor);
        return ARES_OK;
    });
}

void ares_set_regime(void* h, const double* pi, int n, double entropy, int health) {
    if (h == nullptr) return;
    guarded([&] {
        engine(h)->set_regime(pi, n, entropy, health);
        return ARES_OK;
    });
}

int ares_decide(void* h, int64_t ts_ns, AresDecision* out) {
    if (h == nullptr || out == nullptr) return fail(ARES_ERR_NULL, "NULL argument");
    return guarded([&] {
        ares::Decision d;
        const int st = engine(h)->decide(ts_ns, d);
        write_decision(d, out);
        return st;
    });
}

void ares_on_fill(void* h, double qty_btc, double px_usdt, double fee_usdt) {
    if (h == nullptr) return;
    guarded([&] {
        engine(h)->on_fill(qty_btc, px_usdt, fee_usdt);
        return ARES_OK;
    });
}

void ares_portfolio(void* h, AresPortfolio* out) {
    if (h == nullptr || out == nullptr) return;
    guarded([&] {
        write_portfolio(engine(h)->portfolio(), out);
        return ARES_OK;
    });
}

void ares_kill(void* h, int reason) {
    if (h == nullptr) return;
    guarded([&] {
        engine(h)->kill(reason);
        return ARES_OK;
    });
}

void ares_resume(void* h) {
    if (h == nullptr) return;
    guarded([&] {
        engine(h)->resume();
        return ARES_OK;
    });
}

int ares_sim_run(const AresEvents* ev, const char* config_json, const char* params_json, const char* sim_json,
                 AresSimBuffers* buf, AresSimResult* out) {
    if (ev == nullptr || config_json == nullptr || params_json == nullptr || sim_json == nullptr || out == nullptr)
        return fail(ARES_ERR_NULL, "NULL argument");
    *out = AresSimResult{};
    const int st = guarded([&] {
        const ares::EngineConfig cfg = ares::parse_config(ares::json::parse(config_json));
        const ares::Params params = ares::parse_params(ares::json::parse(params_json));
        const ares::SimConfig sc = ares::parse_sim_config(ares::json::parse(sim_json));
        const ares::EventColumns cols{ev->n, ev->ts_ns, ev->kind, ev->side, ev->px_usdt, ev->qty_btc};
        ares::SimSinks sinks;
        if (buf != nullptr && buf->fills != nullptr && buf->fills_cap > 0) {
            sinks.fill = [&](const ares::ExecFill& f) {
                if (out->n_fills_written >= buf->fills_cap) return;
                AresFill& o = buf->fills[out->n_fills_written++];
                o.ts_ns = f.ts_ns;
                o.order_id = f.order_id;
                o.px_usdt = f.px_usdt;
                o.qty_btc = f.qty_btc;
                o.fee_usdt = f.fee_usdt;
                o.mid_usdt = f.mid_usdt;
                o.limit_px_usdt = f.limit_px_usdt;
                o.queue_ahead_btc = f.queue_ahead_btc;
                o.side = f.side == ares::Side::Buy ? 1 : -1;
                o.liquidity = f.liquidity;
                o.cause = f.cause;
                o.regime = f.regime;
            };
        }
        if (buf != nullptr && buf->equity != nullptr && buf->equity_cap > 0) {
            sinks.equity = [&](const ares::EquityPoint& e) {
                if (out->n_equity_written >= buf->equity_cap) return;
                AresEquityPoint& o = buf->equity[out->n_equity_written++];
                o.ts_ns = e.ts_ns;
                o.equity_usdt = e.equity_usdt;
                o.cash_usdt = e.cash_usdt;
                o.inventory_btc = e.inventory_btc;
                o.mid_usdt = e.mid_usdt;
            };
        }
        std::int64_t n_actions = 0;
        sinks.decision = [&](const ares::StepRecord& r, const std::vector<ares::Action>& acts) {
            n_actions += static_cast<std::int64_t>(acts.size());
            if (buf == nullptr) return;
            if (buf->decisions != nullptr && out->n_decisions_written < buf->decisions_cap)
                write_record(r, &buf->decisions[out->n_decisions_written++]);
            if (buf->actions != nullptr)
                for (const ares::Action& a : acts) {
                    if (out->n_actions_written >= buf->actions_cap) break;
                    write_action(r.ts_ns, a, &buf->actions[out->n_actions_written++]);
                }
        };
        const ares::SimSummary s = ares::run_backtest(cols, cfg, params, sc, sinks);
        out->n_actions = n_actions;
        out->pnl_usdt = s.pnl_usdt;
        out->fees_usdt = s.fees_usdt;
        out->max_drawdown = s.max_drawdown;
        out->final_inventory_btc = s.final_inventory_btc;
        out->final_cash_usdt = s.final_cash_usdt;
        out->final_mid_usdt = s.final_mid_usdt;
        out->volume_btc = s.volume_btc;
        out->max_abs_inventory_btc = s.max_abs_inventory_btc;
        out->n_fills = s.n_fills;
        out->n_maker_fills = s.n_maker_fills;
        out->n_taker_fills = s.n_taker_fills;
        out->n_orders = s.n_orders;
        out->n_cancels = s.n_cancels;
        out->n_post_only_rejects = s.n_post_only_rejects;
        out->n_rate_limited = s.n_rate_limited;
        out->n_decisions = s.n_decisions;
        out->n_events = s.n_events;
        out->killed = s.killed ? 1 : 0;
        return ARES_OK;
    });
    out->status = st;
    return st;
}

// ---------------------------------------------------------------- live trader

void* ares_trader_new(const char* config_json, double decision_interval_ms, int flatten_on_kill) {
    if (config_json == nullptr) {
        fail(ARES_ERR_NULL, "config_json is NULL");
        return nullptr;
    }
    if (!(decision_interval_ms >= 0.0) || !std::isfinite(decision_interval_ms)) {
        fail(ARES_ERR_VALIDATION, "decision_interval_ms must be a finite number >= 0");
        return nullptr;
    }
    void* out = nullptr;
    const int st = guarded([&] {
        const ares::EngineConfig cfg = ares::parse_config(ares::json::parse(config_json));
        ares::TraderOptions o;
        o.decision_interval_s = decision_interval_ms * 1e-3;
        o.flatten_on_kill = flatten_on_kill != 0;
        out = new ares::Trader(cfg, o);
        return ARES_OK;
    });
    return st == ARES_OK ? out : nullptr;
}

void ares_trader_free(void* h) { delete trader(h); }

int ares_trader_load_params(void* h, const char* params_json) {
    if (h == nullptr || params_json == nullptr) return fail(ARES_ERR_NULL, "NULL argument");
    return guarded([&] {
        const ares::Params p = ares::parse_params(ares::json::parse(params_json));
        std::string why;
        const int st = trader(h)->load_params(p, &why);
        return st == ARES_OK ? st : fail(st, why);
    });
}

void ares_trader_set_origin(void* h, int64_t ts0_ns) {
    if (h != nullptr) trader(h)->set_origin(ts0_ns);
}

int ares_trader_on_depth(void* h, int64_t ts_ns, int replace, const double* bid_px, const double* bid_qty, int n_bid,
                         const double* ask_px, const double* ask_qty, int n_ask) {
    if (h == nullptr || (n_bid > 0 && (bid_px == nullptr || bid_qty == nullptr)) ||
        (n_ask > 0 && (ask_px == nullptr || ask_qty == nullptr)))
        return fail(ARES_ERR_NULL, "NULL argument");
    if (n_bid < 0 || n_ask < 0) return fail(ARES_ERR_VALIDATION, "negative level count");
    return guarded([&] {
        trader(h)->on_depth(ts_ns, replace != 0, bid_px, bid_qty, n_bid, ask_px, ask_qty, n_ask);
        return ARES_OK;
    });
}

void ares_trader_on_trade(void* h, int64_t ts_ns, double px_usdt, double qty_btc, int aggressor) {
    if (h == nullptr) return;
    guarded([&] {
        trader(h)->on_trade(ts_ns, px_usdt, qty_btc, aggressor);
        return ARES_OK;
    });
}

void ares_trader_set_regime(void* h, const double* pi, int n, double entropy) {
    if (h == nullptr) return;
    guarded([&] {
        trader(h)->set_regime(pi, n, entropy);
        return ARES_OK;
    });
}

void ares_trader_set_health(void* h, int health) {
    if (h == nullptr) return;
    guarded([&] {
        trader(h)->set_health(health);
        return ARES_OK;
    });
}

void ares_trader_report(void* h, int type, int64_t order_id, int side, double px_usdt, double qty_btc,
                        double fee_usdt) {
    if (h == nullptr || type < 0 || type > 5) return;
    guarded([&] {
        ares::Report r;
        r.type = static_cast<ares::ReportType>(type);
        r.order_id = order_id;
        r.side = side_of(side);
        r.px_usdt = px_usdt;
        r.qty_btc = qty_btc;
        r.fee_usdt = fee_usdt;
        ares::apply_report(*trader(h), r);
        return ARES_OK;
    });
}

int ares_trader_step(void* h, int64_t ts_ns, AresDecisionRecord* rec, AresAction* actions, int cap, int* n_actions) {
    if (h == nullptr || rec == nullptr || n_actions == nullptr || (cap > 0 && actions == nullptr))
        return fail(ARES_ERR_NULL, "NULL argument");
    *n_actions = 0;
    return guarded([&] {
        thread_local ares::StepRecord r;
        thread_local std::vector<ares::Action> acts;
        if (!trader(h)->step(ts_ns, r, acts)) return 0;
        write_record(r, rec);
        if (static_cast<int>(acts.size()) > cap) return fail(ARES_ERR_VALIDATION, "action buffer too small");
        for (const ares::Action& a : acts) write_action(ts_ns, a, &actions[(*n_actions)++]);
        return 1;
    });
}

void ares_trader_portfolio(void* h, AresPortfolio* out) {
    if (h == nullptr || out == nullptr) return;
    guarded([&] {
        write_portfolio(trader(h)->engine().portfolio(), out);
        return ARES_OK;
    });
}

void ares_trader_kill(void* h, int reason) {
    if (h == nullptr) return;
    guarded([&] {
        trader(h)->kill(reason);
        return ARES_OK;
    });
}

void ares_trader_resume(void* h) {
    if (h == nullptr) return;
    guarded([&] {
        trader(h)->resume();
        return ARES_OK;
    });
}

int ares_trader_orders(void* h, AresOrderView* out, int cap) {
    if (h == nullptr) return 0;
    const auto& orders = trader(h)->quote_manager().orders();
    int i = 0;
    for (const auto& o : orders) {
        if (out == nullptr || i >= cap) break;
        AresOrderView& v = out[i++];
        v.order_id = o.id;
        v.px_usdt = o.px;
        v.qty_btc = o.qty;
        v.remaining_btc = o.remaining;
        v.side = side_int(o.side);
        v.state = static_cast<int32_t>(o.state);
    }
    return static_cast<int>(orders.size());
}

void ares_trader_book(void* h, double* out) {
    if (h == nullptr || out == nullptr) return;
    const ares::Engine& e = trader(h)->engine();
    const ares::OrderBook& b = e.book();
    const bool bid = b.bid_levels() > 0, ask = b.ask_levels() > 0;
    out[0] = bid ? b.best_bid().price : 0.0;
    out[1] = bid ? b.best_bid().qty : 0.0;
    out[2] = ask ? b.best_ask().price : 0.0;
    out[3] = ask ? b.best_ask().qty : 0.0;
    out[4] = e.features().microprice;
    out[5] = e.features().sigma;
}

// ---------------------------------------------------------------- simulated exchange

void* ares_xsim_new(const char* config_json, const char* sim_json) {
    if (config_json == nullptr || sim_json == nullptr) {
        fail(ARES_ERR_NULL, "NULL argument");
        return nullptr;
    }
    void* out = nullptr;
    const int st = guarded([&] {
        const ares::EngineConfig cfg = ares::parse_config(ares::json::parse(config_json));
        const ares::SimConfig sc = ares::parse_sim_config(ares::json::parse(sim_json));
        out = new XSimHandle(sc, cfg);
        return ARES_OK;
    });
    return st == ARES_OK ? out : nullptr;
}

void ares_xsim_free(void* h) { delete xsim(h); }

void ares_xsim_send_limit(void* h, double t_s, int64_t order_id, int side, double px_usdt, double qty_btc) {
    if (h != nullptr) xsim(h)->ex.send_limit(t_s, order_id, side_of(side), px_usdt, qty_btc);
}

void ares_xsim_send_cancel(void* h, double t_s, int64_t order_id) {
    if (h != nullptr) xsim(h)->ex.send_cancel(t_s, order_id);
}

void ares_xsim_send_market(void* h, double t_s, int64_t order_id, int side, double qty_btc) {
    if (h != nullptr) xsim(h)->ex.send_market(t_s, order_id, side_of(side), qty_btc);
}

void ares_xsim_advance(void* h, double t_s) {
    if (h == nullptr) return;
    guarded([&] {
        xsim(h)->ex.advance(t_s);
        xsim(h)->ex.new_fills().clear();
        return ARES_OK;
    });
}

void ares_xsim_on_depth(void* h, double t_s, int replace, const int32_t* side, const double* px, const double* qty,
                        int n) {
    if (h == nullptr || n < 0 || (n > 0 && (side == nullptr || px == nullptr || qty == nullptr))) return;
    guarded([&] {
        XSimHandle* x = xsim(h);
        x->levels.clear();
        for (int i = 0; i < n; ++i) x->levels.push_back(ares::DepthLevel{side[i], px[i], qty[i]});
        x->ex.on_depth(t_s, replace != 0, x->levels);
        x->ex.refresh_mid();
        x->ex.new_fills().clear();
        return ARES_OK;
    });
}

void ares_xsim_on_trade(void* h, double t_s, int aggressor, double px_usdt, double qty_btc) {
    if (h == nullptr) return;
    guarded([&] {
        xsim(h)->ex.on_trade(t_s, aggressor, px_usdt, qty_btc);
        xsim(h)->ex.new_fills().clear();
        return ARES_OK;
    });
}

int ares_xsim_deliver(void* h, double t_s, AresReport* out, int cap) {
    if (h == nullptr || out == nullptr || cap <= 0) return 0;
    int n = 0;
    guarded([&] {
        // deliver() drains every due report; stop at cap by delivering one at a time.
        xsim(h)->ex.deliver_some(t_s, static_cast<std::size_t>(cap), [&](const ares::Report& r) {
            AresReport& o = out[n++];
            o.t_s = r.t_s;
            o.order_id = r.order_id;
            o.px_usdt = r.px_usdt;
            o.qty_btc = r.qty_btc;
            o.fee_usdt = r.fee_usdt;
            o.type = static_cast<int32_t>(r.type);
            o.side = side_int(r.side);
            o.reject = static_cast<int32_t>(r.reject);
            o.reserved = 0;
        });
        return ARES_OK;
    });
    return n;
}

void ares_xsim_account(void* h, double* out) {
    if (h == nullptr || out == nullptr) return;
    const ares::ExchangeSim& ex = xsim(h)->ex;
    out[0] = ex.account().inventory();
    out[1] = ex.account().cash();
    out[2] = ex.mid();
    out[3] = static_cast<double>(ex.resting_orders());
}

double ares_ac_kappa(double risk_aversion_per_usdt, double sigma_usdt_per_sqrt_s, double impact_eta) {
    return ares::ac_kappa(risk_aversion_per_usdt, sigma_usdt_per_sqrt_s, impact_eta);
}

double ares_ac_fraction(double t_s, double horizon_s, double kappa) { return ares::ac_fraction(t_s, horizon_s, kappa); }

double ares_reservation(double s_usdt, double q_btc, double gamma_per_usdt, double sigma_usdt_per_sqrt_s,
                        double tau_s) {
    return ares::as_reservation(s_usdt, q_btc, gamma_per_usdt, sigma_usdt_per_sqrt_s, tau_s);
}

double ares_total_spread(double gamma_per_usdt, double sigma_usdt_per_sqrt_s, double tau_s, double k_per_usdt) {
    return ares::as_total_spread(gamma_per_usdt, sigma_usdt_per_sqrt_s, tau_s, k_per_usdt);
}

double ares_microprice(double p_bid_usdt, double q_bid_btc, double p_ask_usdt, double q_ask_btc) {
    return ares::microprice(p_bid_usdt, q_bid_btc, p_ask_usdt, q_ask_btc);
}

int ares_compute_quotes(const AresQuoteIn* in, AresQuoteOut* out) {
    if (in == nullptr || out == nullptr) return fail(ARES_ERR_NULL, "NULL argument");
    return guarded([&] {
        ares::MarketInputs m{in->s, in->q, in->sigma_live, in->best_bid, in->best_ask};
        ares::RegimeInputs r;
        r.n = in->n_states;
        for (int i = 0; i < ARES_MAX_REGIMES; ++i) {
            r.pi[i] = in->pi[i];
            r.sigma_bps[i] = in->sigma_bps[i];
            r.k[i] = in->k[i];
        }
        r.alpha = in->alpha;
        ares::QuoteConfig c;
        c.gamma = in->gamma;
        c.tau_s = in->tau_s;
        c.tick = in->tick;
        c.lot = in->lot;
        c.base_size = in->base_size;
        c.q_max = in->q_max;
        c.maker_fee = in->maker_fee;
        c.pull_threshold = in->pull_threshold;
        c.c_entropy_spread = in->c_entropy_spread;
        c.c_entropy_size = in->c_entropy_size;
        c.c_alpha = in->c_alpha;
        c.spread_multiplier = in->spread_multiplier;
        c.size_multiplier = in->size_multiplier;
        const ares::Quotes qt = ares::compute_quotes(m, r, c);
        out->bid = qt.bid;
        out->ask = qt.ask;
        out->bid_size = qt.bid_size;
        out->ask_size = qt.ask_size;
        out->reservation = qt.reservation;
        out->total_spread = qt.total_spread;
        out->sigma = qt.sigma;
        out->k_eff = qt.k_eff;
        out->entropy = qt.entropy;
        out->bid_on = qt.bid_on ? 1 : 0;
        out->ask_on = qt.ask_on ? 1 : 0;
        out->reason = qt.reason;
        return ARES_OK;
    });
}

void* ares_fe_new(int levels, double ofi_level_decay, double ofi_norm_halflife_s, double vol_halflife_s,
                  int imbalance_levels) {
    if (levels <= 0 || imbalance_levels <= 0) return nullptr;
    ares::FeatureConfig cfg;
    cfg.levels = static_cast<std::size_t>(levels);
    cfg.ofi_level_decay = ofi_level_decay;
    cfg.ofi_norm_halflife_s = ofi_norm_halflife_s;
    cfg.vol_halflife_s = vol_halflife_s;
    cfg.imbalance_levels = static_cast<std::size_t>(imbalance_levels);
    return new (std::nothrow) FeatureHandle(cfg);
}

void ares_fe_free(void* h) { delete static_cast<FeatureHandle*>(h); }

int ares_fe_update(void* h, const double* bid_px, const double* bid_qty, int n_bid, const double* ask_px,
                   const double* ask_qty, int n_ask, double t_sec, double* out) {
    if (h == nullptr || out == nullptr || (n_bid > 0 && (bid_px == nullptr || bid_qty == nullptr)) ||
        (n_ask > 0 && (ask_px == nullptr || ask_qty == nullptr)))
        return fail(ARES_ERR_NULL, "NULL argument");
    return guarded([&] {
        auto* fh = static_cast<FeatureHandle*>(h);
        fh->book.clear();
        for (int i = 0; i < n_bid; ++i) fh->book.set_bid(bid_px[i], bid_qty[i]);
        for (int i = 0; i < n_ask; ++i) fh->book.set_ask(ask_px[i], ask_qty[i]);
        const ares::Features& f = fh->fe.update(fh->book, t_sec);
        out[0] = f.ofi;
        out[1] = f.ofi_norm;
        out[2] = f.microprice;
        out[3] = f.imbalance;
        out[4] = f.var_rate;
        out[5] = f.sigma;
        out[6] = f.ready ? 1.0 : 0.0;
        return ARES_OK;
    });
}

int ares_hmm_forward(int64_t T, int K, const double* pi0, const double* A, const double* B, double* alpha, double* c) {
    if (pi0 == nullptr || A == nullptr || B == nullptr || alpha == nullptr || c == nullptr)
        return fail(ARES_ERR_NULL, "NULL argument");
    if (T < 1 || K < 1) return fail(ARES_ERR_VALIDATION, "T and K must be at least 1");
    return guarded([&]() -> int {
        if (!ares::hmm::forward(static_cast<std::size_t>(T), static_cast<std::size_t>(K), pi0, A, B, alpha, c))
            return fail(ARES_ERR_VALIDATION, "an observation has zero likelihood under every state");
        return ARES_OK;
    });
}

int ares_hmm_backward(int64_t T, int K, const double* A, const double* B, const double* c, double* beta) {
    if (A == nullptr || B == nullptr || c == nullptr || beta == nullptr) return fail(ARES_ERR_NULL, "NULL argument");
    if (T < 1 || K < 1) return fail(ARES_ERR_VALIDATION, "T and K must be at least 1");
    return guarded([&] {
        ares::hmm::backward(static_cast<std::size_t>(T), static_cast<std::size_t>(K), A, B, c, beta);
        return ARES_OK;
    });
}

int64_t ares_book_tops(const AresEvents* ev, int64_t* out_ts, int32_t* out_replace, double* out_top, int64_t cap) {
    if (ev == nullptr || (ev->n > 0 && (ev->ts_ns == nullptr || ev->kind == nullptr || ev->side == nullptr ||
                                        ev->px_usdt == nullptr || ev->qty_btc == nullptr)))
        return fail(ARES_ERR_NULL, "NULL argument");
    int64_t n_msg = 0;
    const int st = guarded([&] {
        ares::OrderBook book;
        book.set_max_levels(ares::Engine::kBookMaxLevels);
        int64_t i = 0;
        while (i < ev->n) {
            const int k = ev->kind[i];
            if (k != ares::kEvBookLevel && k != ares::kEvBookClear) {
                ++i;
                continue;
            }
            const int64_t ts = ev->ts_ns[i];
            bool replace = false;
            int64_t j = i;
            for (; j < ev->n && ev->ts_ns[j] == ts &&
                   (ev->kind[j] == ares::kEvBookLevel || ev->kind[j] == ares::kEvBookClear);
                 ++j)
                if (ev->kind[j] == ares::kEvBookClear) replace = true;
            if (replace) book.clear();
            for (int64_t r = i; r < j; ++r) {
                if (ev->kind[r] != ares::kEvBookLevel) continue;
                if (ev->side[r] == 0)
                    book.set_bid(ev->px_usdt[r], ev->qty_btc[r]);
                else
                    book.set_ask(ev->px_usdt[r], ev->qty_btc[r]);
            }
            if (n_msg < cap && out_ts != nullptr && out_replace != nullptr && out_top != nullptr) {
                out_ts[n_msg] = ts;
                out_replace[n_msg] = replace ? 1 : 0;
                double* t = out_top + 4 * n_msg;
                const bool b = book.bid_levels() > 0, a = book.ask_levels() > 0;
                t[0] = b ? book.best_bid().price : 0.0;
                t[1] = b ? book.best_bid().qty : 0.0;
                t[2] = a ? book.best_ask().price : 0.0;
                t[3] = a ? book.best_ask().qty : 0.0;
            }
            ++n_msg;
            i = j;
        }
        return ARES_OK;
    });
    return st == ARES_OK ? n_msg : st;
}

void* ares_rf_new(int K, int C, const double* A, const double* mean, const double* logw, const double* var) {
    if (K < 1 || K > ARES_MAX_REGIMES || C < 1 || A == nullptr || mean == nullptr || logw == nullptr ||
        var == nullptr) {
        fail(ARES_ERR_VALIDATION, "ares_rf_new: bad dimensions or NULL arrays");
        return nullptr;
    }
    for (int i = 0; i < K * C; ++i)
        if (!(var[i] > 0.0)) {
            fail(ARES_ERR_VALIDATION, "ares_rf_new: every component variance must be positive");
            return nullptr;
        }
    void* out = nullptr;
    guarded([&] {
        out = new ares::hmm::OnlineFilter(static_cast<std::size_t>(K), static_cast<std::size_t>(C), A, mean, logw, var);
        return ARES_OK;
    });
    return out;
}

void ares_rf_free(void* h) { delete static_cast<ares::hmm::OnlineFilter*>(h); }

void ares_rf_reset(void* h, const double* pi) {
    if (h != nullptr && pi != nullptr) static_cast<ares::hmm::OnlineFilter*>(h)->reset(pi);
}

void ares_rf_set_reference(void* h, const double* expected_loss) {
    if (h != nullptr && expected_loss != nullptr)
        static_cast<ares::hmm::OnlineFilter*>(h)->set_expected_loss(expected_loss);
}

int ares_rf_step(void* h, double m0, double m1, double* out_pi, double* stats) {
    if (h == nullptr || out_pi == nullptr || stats == nullptr) return 0;
    return static_cast<ares::hmm::OnlineFilter*>(h)->step(m0, m1, out_pi, stats) ? 1 : 0;
}

int64_t ares_rf_run(void* h, int64_t n, const double* m, double* out_pi, double* stats) {
    if (h == nullptr || m == nullptr || out_pi == nullptr || stats == nullptr || n < 0) return 0;
    auto* f = static_cast<ares::hmm::OnlineFilter*>(h);
    const std::size_t K = f->states();
    int64_t t = 0;
    for (; t < n; ++t)
        if (!f->step(m[t], m[t + 1], out_pi + static_cast<std::size_t>(t) * K, stats + static_cast<std::size_t>(t) * 4))
            break;
    return t;
}

}  // extern "C"
