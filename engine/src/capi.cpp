// Implementation of the C interface (ares/capi.h). Every entry point catches
// all exceptions: nothing propagates into Python.

#include "ares/capi.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <new>
#include <string>

#include "ares/config.hpp"
#include "ares/engine.hpp"
#include "ares/features.hpp"
#include "ares/hmm.hpp"
#include "ares/json.hpp"
#include "ares/orderbook.hpp"
#include "ares/params.hpp"
#include "ares/quoting.hpp"
#include "ares/simulator.hpp"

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
            return write_layout<AresDecision>(out, n,
                                              {ARES_OFF(AresDecision, bid_px_usdt), ARES_OFF(AresDecision, bid_qty_btc),
                                               ARES_OFF(AresDecision, ask_px_usdt), ARES_OFF(AresDecision, ask_qty_btc),
                                               ARES_OFF(AresDecision, market_qty_btc),
                                               ARES_OFF(AresDecision, cancel_all), ARES_OFF(AresDecision, market_side),
                                               ARES_OFF(AresDecision, reason), ARES_OFF(AresDecision, quote_flags)});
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
                 ARES_OFF(AresSimBuffers, equity_cap)});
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
        out->bid_px_usdt = d.bid_px_usdt;
        out->bid_qty_btc = d.bid_qty_btc;
        out->ask_px_usdt = d.ask_px_usdt;
        out->ask_qty_btc = d.ask_qty_btc;
        out->market_qty_btc = d.market_qty_btc;
        out->cancel_all = d.cancel_all;
        out->market_side = d.market_side;
        out->reason = d.reason;
        out->quote_flags = d.quote_flags;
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
        const ares::PortfolioView v = engine(h)->portfolio();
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
        const ares::SimSummary s = ares::run_backtest(cols, cfg, params, sc, sinks);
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

}  // extern "C"
