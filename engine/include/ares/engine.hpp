#pragma once
// One trading engine: book, features, Hawkes intensities, portfolio, risk and
// the quote decision. This is what the C interface (ares/capi.h) wraps.
//
// Time: on_depth carries the event time and updates the features per event. The
// single-level book calls and the regime call carry no timestamp, so they are
// stamped with the time of the next decide() call; staleness is measured to
// within one decision interval either way.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ares/config.hpp"
#include "ares/features.hpp"
#include "ares/hawkes.hpp"
#include "ares/orderbook.hpp"
#include "ares/params.hpp"
#include "ares/portfolio.hpp"
#include "ares/quoting.hpp"
#include "ares/risk.hpp"
#include "ares/unwind.hpp"

namespace ares {

enum Status : int {
    kOk = 0,
    kErrNull = -1,
    kErrJson = -2,
    kErrSchema = -3,
    kErrValidation = -4,
    kErrSymbol = -5,
    kErrNotImplemented = -6,
    kErrInternal = -7,
};

enum DecisionReason : int {
    kReasonQuote = 0,  // at least one side quoted
    kReasonNoParams = 1,
    kReasonBookInvalid = 2,
    kReasonPulled = 3,  // liquidation regime or stale data (risk manager)
    kReasonKilled = 4,
    kReasonHealthRed = 5,
    kReasonNoQuote = 6,  // formula declined both sides (fee floor, caps, limits): see quote_flags
};

// Why the decision carries a market order (Decision::market_side != 0).
// Kill switch: flatten; health red: pull and flatten (README section 15); cap breach: sell the excess.
enum MarketCause : int { kMarketNone = 0, kMarketKill = 1, kMarketCapBreach = 2, kMarketHealthRed = 3 };

enum KillReason : int { kKillNone = 0, kKillManual = 1, kKillRisk = 2, kKillHealth = 3 };

struct Decision {
    double bid_px_usdt = 0.0;
    double bid_qty_btc = 0.0;  // 0 = no bid
    double ask_px_usdt = 0.0;
    double ask_qty_btc = 0.0;  // 0 = no ask
    double market_qty_btc = 0.0;
    int cancel_all = 0;
    int market_side = 0;  // +1 buy, -1 sell, 0 none: the kill switch's flattening order
    int reason = kReasonNoParams;
    int quote_flags = 0;  // QuoteReason bits from the formula
    int market_cause = kMarketNone;
};

struct PortfolioView {
    double inventory_btc = 0.0;
    double cash_usdt = 0.0;
    double avg_entry_usdt = 0.0;
    double realized_pnl_usdt = 0.0;
    double unrealized_pnl_usdt = 0.0;
    double fees_usdt = 0.0;
    double equity_usdt = 0.0;
    double peak_equity_usdt = 0.0;
    double drawdown = 0.0;  // fraction of peak equity
    int risk_state = 0;     // 0 ok, 1 pulled, 2 killed
    int kill_reason = kKillNone;
};

class Engine {
public:
    explicit Engine(EngineConfig cfg)
        : cfg_(std::move(cfg)),
          features_(cfg_.features),
          portfolio_(cfg_.start_cash_usdt),
          risk_(RiskLimits{}, cfg_.start_cash_usdt),
          unwind_(cfg_.unwind) {
        book_.set_max_levels(std::max({kBookMaxLevels, cfg_.features.levels, cfg_.features.imbalance_levels}));
    }

    // Depth kept per side (OrderBook::set_max_levels): far beyond the levels read by
    // the features and any realistic sweep, small enough that a deep insert is cheap.
    static constexpr std::size_t kBookMaxLevels = 1000;

    const EngineConfig& config() const { return cfg_; }
    const std::optional<Params>& params() const { return params_; }

    // Atomic: on any failure the previous parameters stay in force.
    int load_params(const Params& p, std::string* why = nullptr) {
        if (p.symbol != cfg_.symbol) {
            if (why) *why = "params symbol " + p.symbol + " does not match config symbol " + cfg_.symbol;
            return kErrSymbol;
        }
        if (cfg_.require_validation && !validation_passes(p, cfg_, why)) return kErrValidation;
        RiskLimits lim;
        lim.q_max = p.q_max_btc;
        lim.max_notional = p.max_notional_usdt;
        lim.daily_loss = p.daily_loss_usdt;
        lim.max_drawdown = p.max_drawdown;
        lim.max_orders_per_min = cfg_.max_orders_per_min;
        lim.pull_threshold = p.pull_liquidation;
        lim.stale_s = cfg_.stale_s;
        if (!params_ || params_->n_states != p.n_states) {
            // A different number of regimes: the old vector means nothing. Quoting waits
            // (stale regime -> pulled) until Python sends one with the new K.
            n_states_ = p.n_states;
            std::fill(std::begin(pi_), std::end(pi_), 0.0);
            pi_[0] = 1.0;
            regime_ts_s_ = -std::numeric_limits<double>::infinity();
            regime_dirty_ = false;
        }
        params_ = p;
        risk_.set_limits(lim);
        if (p.hawkes) {
            hawkes_.mu = p.hawkes->mu;
            hawkes_.alpha = p.hawkes->alpha;
            hawkes_.beta = p.hawkes->beta;
            hawkes_.reset(last_ts_s_);
        }
        return kOk;
    }

    // One exchange depth event (a diff message, or a snapshot when replace is set),
    // applied whole and then fed to the features once at the event's time: the OFI
    // sees every book event, never a half-applied message. A snapshot replaces both
    // sides and is not diffed against the book it replaces. qty 0 removes a level.
    void on_depth(std::int64_t ts_ns, bool replace, const double* bid_px, const double* bid_qty, int n_bid,
                  const double* ask_px, const double* ask_qty, int n_ask) {
        if (replace) {
            book_.clear();
            features_.break_continuity();
        }
        for (int i = 0; i < n_bid; ++i) book_.set_bid(bid_px[i], bid_qty[i]);
        for (int i = 0; i < n_ask; ++i) book_.set_ask(ask_px[i], ask_qty[i]);
        book_dirty_ = true;
        features_.update(book_, static_cast<double>(ts_ns) * 1e-9);
        features_stale_ = false;
    }

    // Single-level form (no timestamp): the features catch up at the next decide().
    // side 0 = bid, 1 = ask; qty 0 removes the level.
    void on_book(int side, double px_usdt, double qty_btc) {
        if (side == 0)
            book_.set_bid(px_usdt, qty_btc);
        else
            book_.set_ask(px_usdt, qty_btc);
        book_dirty_ = true;
        features_stale_ = true;
    }

    // A side is about to be rebuilt (resync): the next book is not diffed against this one.
    void on_clear(int side) {
        if (side == 0)
            book_.clear_bids();
        else
            book_.clear_asks();
        features_.break_continuity();
        book_dirty_ = true;
        features_stale_ = true;
    }

    // aggressor +1 = buyer lifted the ask, -1 = seller hit the bid.
    void on_trade(std::int64_t ts_ns, double /*px_usdt*/, double /*qty_btc*/, int aggressor) {
        const double t = static_cast<double>(ts_ns) * 1e-9;
        last_ts_s_ = t;
        if (params_ && params_->hawkes) hawkes_.on_event(t, aggressor > 0 ? kMarketBuy : kMarketSell);
    }

    // pi must have one entry per regime of the loaded parameter file (any K from 1 to
    // kMaxRegimes before a file is loaded) and sum to 1; anything else is ignored, so
    // the previous vector ages and the staleness guard takes over.
    void set_regime(const double* pi, int n, double entropy, int health) {
        if (pi == nullptr || n < 1 || n > kMaxRegimes) return;
        if (params_ && n != params_->n_states) return;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            if (!(pi[i] >= 0.0)) return;
            sum += pi[i];
        }
        if (!(std::fabs(sum - 1.0) < 1e-6)) return;
        n_states_ = n;
        std::fill(std::begin(pi_), std::end(pi_), 0.0);
        for (int i = 0; i < n; ++i) pi_[i] = pi[i];
        entropy_ = entropy;
        health_ = health;
        regime_dirty_ = true;
        if (health_ >= kHealthStop) kill(kKillHealth);
    }

    // Model-health level alone (no new regime vector, so the regime's age is unchanged).
    void set_health(int health) {
        health_ = health;
        if (health_ >= kHealthStop) kill(kKillHealth);
    }

    int decide(std::int64_t ts_ns, Decision& out) {
        out = Decision{};
        out.cancel_all = 1;
        const double now = static_cast<double>(ts_ns) * 1e-9;
        last_ts_s_ = now;
        if (book_dirty_) {
            book_ts_s_ = now;
            book_dirty_ = false;
        }
        if (regime_dirty_) {
            regime_ts_s_ = now;
            regime_dirty_ = false;
        }
        if (!params_) {
            out.reason = kReasonNoParams;
            return kOk;
        }
        // Only a book changed through on_book/on_clear needs an update here; on_depth
        // already fed every event, and an unchanged book is not a new observation.
        if (features_stale_) {
            features_.update(book_, now);
            features_stale_ = false;
        }
        const Features& f = features_.last();
        if (!book_.valid()) {
            out.reason = kReasonBookInvalid;
            return kOk;
        }
        mark_usdt_ = f.microprice;
        const double equity = portfolio_.equity(mark_usdt_);
        const Params& p = *params_;
        const RiskState rs =
            risk_.on_update(now, equity, pi_[p.liquidation_state()], book_ts_s_, regime_ts_s_, health_);
        if (rs == RiskState::Killed) {
            if (kill_reason_ == kKillNone) kill_reason_ = health_ >= kHealthStop ? kKillHealth : kKillRisk;
            out.reason = kReasonKilled;
            // Kill switch: cancel everything and flatten, in one order if it fits the
            // opposite touch, else along the Almgren–Chriss schedule (ares/unwind.hpp).
            const FlattenOrder fl = risk_.flatten_order(portfolio_.inventory(), cfg_.lot_btc);
            if (!fl.send) {
                unwind_.stop();
                return kOk;
            }
            unwind(now, kMarketKill, 0.0, f, out);
            return kOk;
        }
        if (rs == RiskState::Pulled) {
            const bool red = risk_.pull_cause() == PullCause::HealthRed;
            out.reason = red ? kReasonHealthRed : kReasonPulled;
            // Health red: no model output is trusted, so the inventory is unwound too.
            if (red && std::fabs(portfolio_.inventory()) >= cfg_.lot_btc * (1.0 - 1e-9))
                unwind(now, kMarketHealthRed, 0.0, f, out);
            else
                unwind_.stop();
            return kOk;
        }

        RegimeInputs reg;
        reg.n = p.n_states;
        const bool fallback = now - regime_ts_s_ > cfg_.regime_fallback_s;
        double sig_max = 0.0, k_min = std::numeric_limits<double>::infinity();
        for (int i = 0; i < reg.n; ++i) {
            reg.pi[i] = pi_[i];
            sig_max = std::fmax(sig_max, p.sigma_bps[static_cast<std::size_t>(i)]);
            k_min = std::fmin(k_min, p.fill_k[static_cast<std::size_t>(i)]);
        }
        for (int i = 0; i < reg.n; ++i) {
            // A late regime vector falls back to the most conservative regime's parameters.
            reg.sigma_bps[i] = fallback ? sig_max : p.sigma_bps[static_cast<std::size_t>(i)];
            reg.k[i] = fallback ? k_min : p.fill_k[static_cast<std::size_t>(i)];
        }

        QuoteConfig qc;
        qc.gamma = p.gamma_per_usdt;
        qc.tau_s = p.tau_s;
        qc.tick = cfg_.tick_usdt;
        qc.lot = cfg_.lot_btc;
        qc.base_size = cfg_.quote_size_btc;
        qc.q_max = p.q_max_btc;
        qc.maker_fee = cfg_.maker_fee_rate;
        qc.pull_threshold = p.pull_liquidation;
        qc.c_entropy_spread = p.entropy_widen;
        qc.c_entropy_size = cfg_.entropy_shrink;
        if (health_ == kHealthAmber) {
            qc.spread_multiplier = cfg_.amber_spread_mult;
            qc.size_multiplier = cfg_.amber_size_mult;
        }
        MarketInputs m{mark_usdt_, portfolio_.inventory(), f.ready ? f.sigma : 0.0, book_.best_bid().price,
                       book_.best_ask().price};
        const Quotes q = compute_quotes(m, reg, qc);
        out.quote_flags = q.reason;
        const double inv = portfolio_.inventory();
        // Inventory above the cap (a reload lowered q_max, or fills overshot it): unwind
        // the excess along the same schedule while quoting carries on.
        if (std::fabs(inv) > p.q_max_btc + 0.5 * cfg_.lot_btc)
            unwind(now, kMarketCapBreach, p.q_max_btc, f, out);
        else
            unwind_.stop();
        if (q.bid_on && risk_.check_limits(Side::Buy, q.bid, q.bid_size, inv) == Verdict::Approve) {
            out.bid_px_usdt = q.bid;
            out.bid_qty_btc = q.bid_size;
        }
        if (q.ask_on && risk_.check_limits(Side::Sell, q.ask, q.ask_size, inv) == Verdict::Approve) {
            out.ask_px_usdt = q.ask;
            out.ask_qty_btc = q.ask_size;
        }
        if (out.bid_qty_btc > 0.0 || out.ask_qty_btc > 0.0) {
            out.cancel_all = 0;
            out.reason = kReasonQuote;
        } else {
            out.reason = (q.reason & kPulledLiquidation) ? kReasonPulled : kReasonNoQuote;
        }
        return kOk;
    }

    // qty_btc is signed: + bought, - sold. fee_usdt as charged by the exchange.
    void on_fill(double qty_btc, double px_usdt, double fee_usdt) {
        if (qty_btc == 0.0) return;
        portfolio_.on_fill(qty_btc > 0.0 ? Side::Buy : Side::Sell, px_usdt, std::fabs(qty_btc), fee_usdt);
    }

    PortfolioView portfolio() const {
        PortfolioView v;
        v.inventory_btc = portfolio_.inventory();
        v.cash_usdt = portfolio_.cash();
        v.avg_entry_usdt = portfolio_.avg_entry();
        v.realized_pnl_usdt = portfolio_.realized_pnl();
        v.fees_usdt = portfolio_.fees();
        const double mark = mark_usdt_ > 0.0 ? mark_usdt_ : portfolio_.avg_entry();
        v.unrealized_pnl_usdt = portfolio_.unrealized_pnl(mark);
        v.equity_usdt = portfolio_.equity(mark);
        v.peak_equity_usdt = std::fmax(risk_.peak_equity(), v.equity_usdt);
        v.drawdown = v.peak_equity_usdt > 0.0 ? (v.peak_equity_usdt - v.equity_usdt) / v.peak_equity_usdt : 0.0;
        v.risk_state = static_cast<int>(risk_.state());
        v.kill_reason = kill_reason_;
        return v;
    }

    void kill(int reason) {
        kill_reason_ = reason == kKillNone ? kKillManual : reason;
        risk_.kill(reason == kKillHealth ? "model health stop" : reason == kKillRisk ? "risk" : "manual kill");
    }

    void resume() {
        kill_reason_ = kKillNone;
        risk_.resume(portfolio_.equity(mark_usdt_ > 0.0 ? mark_usdt_ : portfolio_.avg_entry()));
        if (health_ >= kHealthStop) health_ = kHealthRed;  // a human resumed; quoting waits for health to recover
    }

    const Unwinder& unwinder() const { return unwind_; }
    double hawkes_intensity(std::size_t type) const { return hawkes_.intensity(type); }
    int n_states() const { return n_states_; }
    const double* regime() const { return pi_; }
    int health() const { return health_; }
    const RiskManager& risk() const { return risk_; }
    RiskManager& risk() { return risk_; }
    double mark() const { return mark_usdt_; }
    const Features& features() const { return features_.last(); }
    const OrderBook& book() const { return book_; }

private:
    // Price volatility for the schedule: the live estimate or the most volatile
    // regime's, whichever is larger (the conservative choice unwinds faster).
    void start_unwind(double now, double floor_btc, double sigma_live, bool ready) {
        if (!params_) return;  // never without parameters: decide() returns before quoting
        const Params& p = *params_;
        double sig_bps = 0.0;
        for (int i = 0; i < p.n_states; ++i) sig_bps = std::fmax(sig_bps, p.sigma_bps[static_cast<std::size_t>(i)]);
        const double sigma = std::fmax(ready ? sigma_live : 0.0, sig_bps * mark_usdt_ * 1e-4);
        const double abs_q = std::fabs(portfolio_.inventory());
        const Level touch = portfolio_.inventory() > 0.0 ? book_.best_bid() : book_.best_ask();
        unwind_.start(now, abs_q, floor_btc, sigma, abs_q - floor_btc <= touch.qty);
    }

    // Continue the unwind for this cause, or start one (a new cause or floor restarts the schedule).
    void unwind(double now, int cause, double floor_btc, const Features& f, Decision& out) {
        if (!unwind_.active() || unwind_cause_ != cause || unwind_.floor_btc() != floor_btc) {
            start_unwind(now, floor_btc, f.sigma, f.ready);
            unwind_cause_ = cause;
        }
        unwind_slice(now, cause, out);
    }

    void unwind_slice(double now, int cause, Decision& out) {
        const double q = portfolio_.inventory();
        const std::size_t n = static_cast<std::size_t>(cfg_.unwind.depth_levels);
        double depth = 0.0;
        if (q > 0.0)
            book_.bids(n, levels_);
        else
            book_.asks(n, levels_);
        for (const Level& l : levels_) depth += l.qty;
        const double qty = unwind_.slice(now, std::fabs(q), depth, cfg_.lot_btc);
        if (qty > 0.0) {
            out.market_side = q > 0.0 ? -1 : 1;
            out.market_qty_btc = qty;
            out.market_cause = cause;
        }
    }

    EngineConfig cfg_;
    OrderBook book_;
    FeatureEngine features_;
    Portfolio portfolio_;
    RiskManager risk_;
    Unwinder unwind_;
    int unwind_cause_ = kMarketNone;
    std::vector<Level> levels_;
    Hawkes4 hawkes_;
    std::optional<Params> params_;
    int n_states_ = 3;
    double pi_[kMaxRegimes] = {1.0, 0.0, 0.0, 0.0};
    double entropy_ = 0.0;
    int health_ = kHealthGreen;
    int kill_reason_ = kKillNone;
    bool book_dirty_ = false;
    bool features_stale_ = true;  // the book changed since the features last saw it
    bool regime_dirty_ = false;
    double book_ts_s_ = -std::numeric_limits<double>::infinity();
    double regime_ts_s_ = -std::numeric_limits<double>::infinity();
    double last_ts_s_ = 0.0;
    double mark_usdt_ = 0.0;
};

}  // namespace ares
