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

#define ARES_ABI_VERSION 3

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

/* Recorded events for a whole C++ backtest (columnar, all arrays of length n). */
typedef struct AresEvents {
    int64_t n;
    const int64_t* ts_ns;
    const int32_t* kind; /* 0 book level, 1 book clear, 2 trade, 3 regime */
    const int32_t* side;
    const double* px_usdt;
    const double* qty_btc;
} AresEvents;

typedef struct AresSimResult {
    double pnl_usdt;
    double fees_usdt;
    double max_drawdown;
    int64_t n_fills;
    int32_t status;
} AresSimResult;

/* Research helpers: the quote formula as a pure function (C++/Python equivalence tests). */
typedef struct AresQuoteIn {
    double s, q, sigma_live, best_bid, best_ask;
    double pi[3], sigma_bps[3], k[3];
    double alpha;
    double gamma, tau_s, tick, lot, base_size, q_max, maker_fee, pull_threshold;
    double c_entropy_spread, c_entropy_size, c_alpha, spread_multiplier, size_multiplier;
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
    ARES_STRUCT_QUOTE_OUT = 5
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

/* Market data. side 0 = bid, 1 = ask; qty 0 removes the level. aggressor +1 buy, -1 sell. */
ARES_API void ares_on_book(void* h, int side, double px_usdt, double qty_btc);
ARES_API void ares_on_clear(void* h, int side);
ARES_API void ares_on_trade(void* h, int64_t ts_ns, double px_usdt, double qty_btc, int aggressor);

/* Regime vector and model-health level (0 green, 1 amber, 2 red, 3 stop) from Python. */
ARES_API void ares_set_regime(void* h, const double* pi, int n, double entropy, int health);
ARES_API int ares_decide(void* h, int64_t ts_ns, AresDecision* out);

/* Exchange fill: qty signed (+ bought, - sold), fee in USDT as charged. */
ARES_API void ares_on_fill(void* h, double qty_btc, double px_usdt, double fee_usdt);
ARES_API void ares_portfolio(void* h, AresPortfolio* out);

ARES_API void ares_kill(void* h, int reason);
ARES_API void ares_resume(void* h);

/* Whole backtest in C++ (the simulator milestone); returns ARES_ERR_NOT_IMPLEMENTED until then. */
ARES_API int ares_sim_run(const AresEvents* ev, const char* config_json, const char* params_json, AresSimResult* out);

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

#ifdef __cplusplus
}
#endif

#endif /* ARES_CAPI_H */
