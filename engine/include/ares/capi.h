/*
 * ARES-XTS C interface: engine <-> Python (contract 1, docs/contracts/README.md).
 *
 * Plain C functions over fixed-layout structs, loaded with ctypes. No exception
 * crosses this boundary; calls that can fail return a status code (0 = ok).
 * Every struct is mirrored by a ctypes.Structure in strategy/ares/core/engine.py,
 * and a contract test compares sizes and field offsets via ares_struct_layout.
 *
 * Changing anything here requires bumping ARES_ABI_VERSION and updating the
 * Python side in the same pull request.
 */
#ifndef ARES_CAPI_H
#define ARES_CAPI_H

#include <stdint.h>

#if defined(_WIN32)
#define ARES_API __declspec(dllexport)
#else
#define ARES_API __attribute__((visibility("default")))
#endif

#define ARES_ABI_VERSION 6
#define ARES_MAX_REGIMES 4

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes. */
enum {
    ARES_OK = 0,
    ARES_ERR_NULL = -1,
    ARES_ERR_JSON = -2,
    ARES_ERR_SCHEMA = -3,
    ARES_ERR_VALIDATION = -4,
    ARES_ERR_SYMBOL = -5,
    ARES_ERR_NOT_IMPLEMENTED = -6,
    ARES_ERR_INTERNAL = -7
};

/* Quotes or an unwind slice for now, already risk-checked. Size 0 = no quote on that side. */
typedef struct AresDecision {
    double bid_px_usdt;
    double bid_qty_btc;
    double ask_px_usdt;
    double ask_qty_btc;
    double market_qty_btc; /* unwind slice size, BTC */
    int32_t cancel_all;    /* 1 = cancel every resting quote */
    int32_t market_side;   /* +1 buy, -1 sell, 0 none */
    int32_t reason;        /* DecisionReason in ares/engine.hpp */
    int32_t quote_flags;   /* QuoteReason bits in ares/quoting.hpp */
    int32_t market_cause; /* why there is a market order: 0 none, 1 kill switch, 2 inventory-cap breach, 3 health red */
} AresDecision;

typedef struct AresPortfolio {
    double inventory_btc;
    double cash_usdt;
    double avg_entry_usdt;
    double realized_pnl_usdt;
    double unrealized_pnl_usdt;
    double fees_usdt;
    double equity_usdt;
    double peak_equity_usdt;
    double drawdown;    /* fraction of peak equity */
    int32_t risk_state; /* 0 ok, 1 pulled, 2 killed */
    int32_t kill_reason;
} AresPortfolio;

/* Recorded events for a whole C++ backtest: columnar, all arrays of length n, ts_ns non-decreasing.
     kind 0  book level: side 0 bid / 1 ask, px, qty (0 removes the level). Consecutive kind 0/1 rows
             with the same ts_ns form one depth message, applied whole.
     kind 1  book clear: the depth message it starts (same ts_ns) is a full snapshot (resync).
     kind 2  trade: side = aggressor (+1 buyer lifted the ask, -1 seller hit the bid), px, qty.
     kind 3  regime: K consecutive rows with the same ts_ns, side = state index 0..K-1, px = probability.
     kind 4  model health: side = level (0 green, 1 amber, 2 red, 3 stop). */
typedef struct AresEvents {
    int64_t n;
    const int64_t* ts_ns;
    const int32_t* kind;
    const int32_t* side;
    const double* px_usdt;
    const double* qty_btc;
} AresEvents;

/* One simulated execution. */
typedef struct AresFill {
    int64_t ts_ns; /* exchange time of the execution */
    int64_t order_id;
    double px_usdt;
    double qty_btc;         /* > 0 */
    double fee_usdt;        /* as charged; negative is a rebate */
    double mid_usdt;        /* market mid at the execution */
    double limit_px_usdt;   /* the order's limit price, 0 for a market order */
    double queue_ahead_btc; /* visible volume still ahead of the order at the execution */
    int32_t side;           /* +1 bought, -1 sold */
    int32_t liquidity;      /* 0 maker, 1 taker */
    int32_t cause;          /* 0 trade at the order's price, 1 trade through it, 2 book crossed it, 3 market order */
    int32_t regime;         /* most likely regime at the execution */
} AresFill;

typedef struct AresEquityPoint {
    int64_t ts_ns;
    double equity_usdt; /* cash + inventory at the mid */
    double cash_usdt;
    double inventory_btc;
    double mid_usdt;
} AresEquityPoint;

/* One decision as made (ares/trader.hpp StepRecord): the engine's targets, the quote manager's
   plan flags and what was sent. The record the live/backtest parity test compares. */
typedef struct AresDecisionRecord {
    int64_t ts_ns;
    double bid_px_usdt;
    double bid_qty_btc;
    double ask_px_usdt;
    double ask_qty_btc;
    double market_qty_btc;
    int32_t reason;       /* DecisionReason */
    int32_t quote_flags;  /* QuoteReason bits */
    int32_t plan_flags;   /* QuotePlanFlag bits (ares/quote_manager.hpp) */
    int32_t market_side;  /* +1 buy, -1 sell, 0 none */
    int32_t market_cause; /* 0 none, 1 kill switch, 2 inventory-cap breach, 3 health red */
    int32_t cancel_all;
    int32_t n_cancels;
    int32_t n_places;
    int32_t n_market;
    int32_t n_risk_rejected; /* places refused by the pre-trade check */
    int32_t risk_state;      /* 0 ok, 1 pulled, 2 killed */
    int32_t reserved;
} AresDecisionRecord;

/* One order action sent by a decision. type 0 cancel, 1 place (post-only limit), 2 market. */
typedef struct AresAction {
    int64_t ts_ns; /* the decision's time */
    int64_t order_id;
    double px_usdt; /* 0 for cancel and market */
    double qty_btc; /* 0 for cancel */
    int32_t type;
    int32_t side; /* +1 buy, -1 sell (0 for cancel) */
} AresAction;

/* Caller-owned output buffers; any pointer may be NULL (capacity ignored). When a buffer is
   full the run continues and the totals in AresSimResult still count everything. */
typedef struct AresSimBuffers {
    AresFill* fills;
    int64_t fills_cap;
    AresEquityPoint* equity;
    int64_t equity_cap;
    AresDecisionRecord* decisions;
    int64_t decisions_cap;
    AresAction* actions;
    int64_t actions_cap;
} AresSimBuffers;

typedef struct AresSimResult {
    double pnl_usdt; /* final equity at the mid minus starting cash, after fees */
    double fees_usdt;
    double max_drawdown; /* fraction of peak equity, over the equity samples and every fill */
    double final_inventory_btc;
    double final_cash_usdt;
    double final_mid_usdt;
    double volume_btc;
    double max_abs_inventory_btc;
    int64_t n_fills;
    int64_t n_maker_fills;
    int64_t n_taker_fills;
    int64_t n_orders;  /* limit and market orders sent */
    int64_t n_cancels; /* cancels sent */
    int64_t n_post_only_rejects;
    int64_t n_rate_limited; /* orders refused by the exchange rate limit or the risk order-rate rule */
    int64_t n_decisions;
    int64_t n_events;
    int64_t n_fills_written;
    int64_t n_equity_written;
    int64_t n_actions; /* actions sent (cancels, places, market orders) */
    int64_t n_decisions_written;
    int64_t n_actions_written;
    int32_t killed; /* 1 if the kill switch fired */
    int32_t status;
} AresSimResult;

/* A report from the simulated exchange (ares/simulator.hpp), as the strategy receives it.
   type 0 ack, 1 reject, 2 fill, 3 cancelled, 4 cancel rejected (nothing resting), 5 market order
   done. reject 0 none, 1 post-only, 2 rate limit, 3 no liquidity. */
typedef struct AresReport {
    double t_s; /* delivery time, seconds since the exchange's origin */
    int64_t order_id;
    double px_usdt;
    double qty_btc; /* > 0 */
    double fee_usdt;
    int32_t type;
    int32_t side; /* +1 buy, -1 sell */
    int32_t reject;
    int32_t reserved;
} AresReport;

/* A working order as the trader's quote manager sees it. state 0 pending new, 1 live, 2 pending cancel. */
typedef struct AresOrderView {
    int64_t order_id;
    double px_usdt;
    double qty_btc;
    double remaining_btc;
    int32_t side;
    int32_t state;
} AresOrderView;

/* Research helpers: the quote formula as a pure function (C++/Python equivalence tests). */
typedef struct AresQuoteIn {
    double s, q, sigma_live, best_bid, best_ask;
    double pi[ARES_MAX_REGIMES], sigma_bps[ARES_MAX_REGIMES], k[ARES_MAX_REGIMES]; /* first n_states used */
    double alpha;
    double gamma, tau_s, tick, lot, base_size, q_max, maker_fee, pull_threshold;
    double c_entropy_spread, c_entropy_size, c_alpha, spread_multiplier, size_multiplier;
    int32_t n_states; /* K, 1 to ARES_MAX_REGIMES; state K-1 is the liquidation regime */
} AresQuoteIn;

typedef struct AresQuoteOut {
    double bid, ask, bid_size, ask_size, reservation, total_spread, sigma, k_eff, entropy;
    int32_t bid_on, ask_on, reason;
} AresQuoteOut;

/* Struct ids for ares_struct_layout. */
enum {
    ARES_STRUCT_DECISION = 0,
    ARES_STRUCT_PORTFOLIO = 1,
    ARES_STRUCT_EVENTS = 2,
    ARES_STRUCT_SIM_RESULT = 3,
    ARES_STRUCT_QUOTE_IN = 4,
    ARES_STRUCT_QUOTE_OUT = 5,
    ARES_STRUCT_FILL = 6,
    ARES_STRUCT_EQUITY_POINT = 7,
    ARES_STRUCT_SIM_BUFFERS = 8,
    ARES_STRUCT_DECISION_RECORD = 9,
    ARES_STRUCT_ACTION = 10,
    ARES_STRUCT_REPORT = 11,
    ARES_STRUCT_ORDER_VIEW = 12
};

ARES_API int ares_abi_version(void);
/* Message of the last failure on this thread (empty if none). Returns its length. */
ARES_API int ares_last_error(char* buf, int len);
/* Writes sizeof(struct) then each field offset, in declaration order. Returns the count written, or -1. */
ARES_API int ares_struct_layout(int which, int64_t* out, int n);

/* Engine lifecycle. ares_engine_new returns NULL on an invalid config (see ares_last_error). */
ARES_API void* ares_engine_new(const char* config_json);
ARES_API void ares_engine_free(void* h);
/* Atomic hot reload: on error the previous parameters stay in force. */
ARES_API int ares_load_params(void* h, const char* params_json);

/* Market data, live path: one exchange depth event (a diff message) in a single call, applied
   whole, then the features are updated once at ts_ns (exchange event time). replace = 1 means
   the levels are a full snapshot (resync): both sides are cleared first and the OFI is not
   computed across it. qty 0 removes a level. Use either this or ares_on_book for one engine,
   not both: the two stamp the features with different clocks. */
ARES_API int ares_on_depth(void* h, int64_t ts_ns, int replace, const double* bid_px, const double* bid_qty, int n_bid,
                           const double* ask_px, const double* ask_qty, int n_ask);
/* Single-level form: side 0 = bid, 1 = ask; qty 0 removes the level. The features catch up at
   the next ares_decide. ares_on_clear starts a resync of one side. aggressor +1 buy, -1 sell. */
ARES_API void ares_on_book(void* h, int side, double px_usdt, double qty_btc);
ARES_API void ares_on_clear(void* h, int side);
ARES_API void ares_on_trade(void* h, int64_t ts_ns, double px_usdt, double qty_btc, int aggressor);

/* Regime vector (n = K of the loaded parameter file) and model-health level (0 green, 1 amber,
   2 red, 3 stop) from Python. A vector of the wrong length, or not summing to 1, is ignored. */
ARES_API void ares_set_regime(void* h, const double* pi, int n, double entropy, int health);
ARES_API int ares_decide(void* h, int64_t ts_ns, AresDecision* out);

/* Exchange fill: qty signed (+ bought, - sold), fee in USDT as charged. */
ARES_API void ares_on_fill(void* h, double qty_btc, double px_usdt, double fee_usdt);
ARES_API void ares_portfolio(void* h, AresPortfolio* out);

ARES_API void ares_kill(void* h, int reason);
ARES_API void ares_resume(void* h);

/* Whole-day backtest in one call (ares/simulator.hpp): the engine quotes through the quote manager
   into a simulated exchange with queue positions, latency, fees and rate limits. config_json is
   config/base.json, params_json a parameter file, sim_json config/sim.json. buf may be NULL. */
ARES_API int ares_sim_run(const AresEvents* ev, const char* config_json, const char* params_json, const char* sim_json,
                          AresSimBuffers* buf, AresSimResult* out);

/* Live trader (ares/trader.hpp): the engine, the quote manager and the pre-trade check, the
   same object the backtest drives, so live decisions are made by the backtest's code.
   decision_interval_ms as in config/sim.json; flatten_on_kill 1 sends the engine's market
   orders. Times are exchange nanoseconds; the first market event sets the origin unless
   ares_trader_set_origin was called. Order ids are assigned by the trader (1, 2, ...). */
ARES_API void* ares_trader_new(const char* config_json, double decision_interval_ms, int flatten_on_kill);
ARES_API void ares_trader_free(void* h);
ARES_API int ares_trader_load_params(void* h, const char* params_json); /* atomic hot reload */
ARES_API void ares_trader_set_origin(void* h, int64_t ts0_ns);
ARES_API int ares_trader_on_depth(void* h, int64_t ts_ns, int replace, const double* bid_px, const double* bid_qty,
                                  int n_bid, const double* ask_px, const double* ask_qty, int n_ask);
ARES_API void ares_trader_on_trade(void* h, int64_t ts_ns, double px_usdt, double qty_btc, int aggressor);
/* Regime vector sent with the trader's current health level (as the backtest does). */
ARES_API void ares_trader_set_regime(void* h, const double* pi, int n, double entropy);
ARES_API void ares_trader_set_health(void* h, int health);
/* Order reports. type as AresReport.type; side +1 buy / -1 sell; qty > 0 for a fill. */
ARES_API void ares_trader_report(void* h, int type, int64_t order_id, int side, double px_usdt, double qty_btc,
                                 double fee_usdt);
/* One decision if the decision interval allows: returns 1 and fills rec and up to cap actions
   (n_actions gets the number written), 0 if skipped, negative on error. */
ARES_API int ares_trader_step(void* h, int64_t ts_ns, AresDecisionRecord* rec, AresAction* actions, int cap,
                              int* n_actions);
ARES_API void ares_trader_portfolio(void* h, AresPortfolio* out);
ARES_API void ares_trader_kill(void* h, int reason);
ARES_API void ares_trader_resume(void* h);
/* Working orders (up to cap); returns how many there are. */
ARES_API int ares_trader_orders(void* h, AresOrderView* out, int cap);
/* out[6] = {best bid, bid qty, best ask, ask qty, microprice feature, sigma feature}; 0 when empty. */
ARES_API void ares_trader_book(void* h, double* out);

/* Simulated exchange alone (ares/simulator.hpp ExchangeSim), for a replay gateway that answers
   the live loop exactly as the backtest's exchange would. Times are seconds since an origin the
   caller chooses (the backtest uses its first event). side +1 buy, -1 sell. */
ARES_API void* ares_xsim_new(const char* config_json, const char* sim_json);
ARES_API void ares_xsim_free(void* h);
ARES_API void ares_xsim_send_limit(void* h, double t_s, int64_t order_id, int side, double px_usdt, double qty_btc);
ARES_API void ares_xsim_send_cancel(void* h, double t_s, int64_t order_id);
ARES_API void ares_xsim_send_market(void* h, double t_s, int64_t order_id, int side, double qty_btc);
ARES_API void ares_xsim_advance(void* h, double t_s);
/* One depth message: levels as (side 0/1, px, qty) columns. */
ARES_API void ares_xsim_on_depth(void* h, double t_s, int replace, const int32_t* side, const double* px,
                                 const double* qty, int n);
ARES_API void ares_xsim_on_trade(void* h, double t_s, int aggressor, double px_usdt, double qty_btc);
/* Reports due at or before t_s, at most cap; returns how many were written (call again while it
   returns cap). */
ARES_API int ares_xsim_deliver(void* h, double t_s, AresReport* out, int cap);
/* out[4] = {inventory BTC, cash USDT, mid USDT, resting orders}. */
ARES_API void ares_xsim_account(void* h, double* out);

/* Almgren–Chriss schedule (ares/unwind.hpp): kappa, and the fraction still held at t. */
ARES_API double ares_ac_kappa(double risk_aversion_per_usdt, double sigma_usdt_per_sqrt_s, double impact_eta);
ARES_API double ares_ac_fraction(double t_s, double horizon_s, double kappa);

ARES_API double ares_reservation(double s_usdt, double q_btc, double gamma_per_usdt, double sigma_usdt_per_sqrt_s,
                                 double tau_s);
ARES_API double ares_total_spread(double gamma_per_usdt, double sigma_usdt_per_sqrt_s, double tau_s, double k_per_usdt);
ARES_API double ares_microprice(double p_bid_usdt, double q_bid_btc, double p_ask_usdt, double q_ask_btc);
ARES_API int ares_compute_quotes(const AresQuoteIn* in, AresQuoteOut* out);

/* Feature engine replay: the live feature code fed one book snapshot at a time. */
ARES_API void* ares_fe_new(int levels, double ofi_level_decay, double ofi_norm_halflife_s, double vol_halflife_s,
                           int imbalance_levels);
ARES_API void ares_fe_free(void* h);
/* out[7] = {ofi, ofi_norm, microprice, imbalance, var_rate, sigma, ready}. */
ARES_API int ares_fe_update(void* h, const double* bid_px, const double* bid_qty, int n_bid, const double* ask_px,
                            const double* ask_qty, int n_ask, double t_sec, double* out);

/* Regime HMM recursions on scaled likelihoods (ares/hmm.hpp; reference: strategy/ares/models/regime.py).
   Row-major: A is K x K; B, alpha and beta are T x K. Forward writes filtered probabilities and the
   per-step normalisers c[T]; backward takes that c. ARES_ERR_VALIDATION on T < 1 or K < 1, and from
   forward at a step no state can explain (c = 0). */
ARES_API int ares_hmm_forward(int64_t T, int K, const double* pi0, const double* A, const double* B, double* alpha,
                              double* c);
ARES_API int ares_hmm_backward(int64_t T, int K, const double* A, const double* B, const double* c, double* beta);

/* Top of book after every depth message of an event stream (kinds 0/1 grouped by time exactly as
   ares_sim_run groups them; other kinds skipped), using the engine's order book: what the live
   loop reads from its engine after each message. out_ts[cap], out_replace[cap], out_top[4 * cap]
   = {bid px, bid qty, ask px, ask qty} (0 for an empty side). Returns the number of messages
   (more than cap means the buffers were too small), or a negative status. */
ARES_API int64_t ares_book_tops(const AresEvents* ev, int64_t* out_ts, int32_t* out_replace, double* out_top,
                                int64_t cap);

/* Online regime filter (ares/hmm.hpp OnlineFilter): one causal step per grid interval, shared
   by the live loop and the backtest's event builder. Component arrays are K x C, row-major:
   mean (bps), logw (log weight of each jump count) and var (bps^2). A step takes two grid
   microprices; out_pi[K] gets the posterior, stats[4] = {x bps, log p(x | past), PIT, the
   log-loss the model expects at this step}. Returns 1, or 0 when the microprices cannot make
   a return (nothing changes). ares_rf_set_reference sets the expected log-loss per state. */
ARES_API void* ares_rf_new(int K, int C, const double* A, const double* mean, const double* logw, const double* var);
ARES_API void ares_rf_free(void* h);
ARES_API void ares_rf_reset(void* h, const double* pi);
ARES_API void ares_rf_set_reference(void* h, const double* expected_loss);
ARES_API int ares_rf_step(void* h, double m0, double m1, double* out_pi, double* stats);
/* n steps over consecutive microprices m[0..n] of one stretch: out_pi[n*K], stats[n*4]. Returns
   the number of steps taken (stops at the first invalid microprice). */
ARES_API int64_t ares_rf_run(void* h, int64_t n, const double* m, double* out_pi, double* stats);

#ifdef __cplusplus
}
#endif

#endif /* ARES_CAPI_H */
