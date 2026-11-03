#pragma once
// One trading engine: book, features, Hawkes intensities, portfolio, risk and
// the quote decision. This is what the C interface (ares/capi.h) wraps.
//
// Time: the book and regime calls carry no timestamp (contract), so each is
// stamped with the time of the next decide() call. Staleness is therefore
// measured to within one decision interval.

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "ares/config.hpp"
#include "ares/features.hpp"
#include "ares/hawkes.hpp"
#include "ares/orderbook.hpp"
#include "ares/portfolio.hpp"
#include "ares/quoting.hpp"
#include "ares/risk.hpp"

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

enum Health : int { kHealthGreen = 0, kHealthAmber = 1, kHealthRed = 2, kHealthStop = 3 };

enum KillReason : int { kKillNone = 0, kKillManual = 1, kKillRisk = 2, kKillHealth = 3 };

struct Decision {
    double bid_px_usdt = 0.0;
    double bid_qty_btc = 0.0;  // 0 = no bid
    double ask_px_usdt = 0.0;
    double ask_qty_btc = 0.0;  // 0 = no ask
    double market_qty_btc = 0.0;
    int cancel_all = 0;
    int market_side = 0;  // +1 buy, -1 sell, 0 none (unwind slices arrive with the unwind scheduler)
    int reason = kReasonNoParams;
    int quote_flags = 0;  // QuoteReason bits from the formula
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
          risk_(RiskLimits{}, cfg_.start_cash_usdt) {}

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

    // side 0 = bid, 1 = ask; qty 0 removes the level.
    void on_book(int side, double px_usdt, double qty_btc) {
        if (side == 0)
            book_.set_bid(px_usdt, qty_btc);
        else
            book_.set_ask(px_usdt, qty_btc);
        book_dirty_ = true;
    }

    void on_clear(int side) {
        for (const auto& l : (side == 0 ? book_.bids(book_.bid_levels()) : book_.asks(book_.ask_levels()))) {
            on_book(side, l.price, 0.0);
        }
        book_dirty_ = true;
    }

    // aggressor +1 = buyer lifted the ask, -1 = seller hit the bid.
    void on_trade(std::int64_t ts_ns, double /*px_usdt*/, double /*qty_btc*/, int aggressor) {
        const double t = static_cast<double>(ts_ns) * 1e-9;
        last_ts_s_ = t;
        if (params_ && params_->hawkes) hawkes_.on_event(t, aggressor > 0 ? kMarketBuy : kMarketSell);
    }

    void set_regime(const double* pi, int n, double entropy, int health) {
        if (pi == nullptr || n != kRegimes) return;
        double sum = 0.0;
        for (int i = 0; i < kRegimes; ++i) {
            if (!(pi[i] >= 0.0)) return;
            sum += pi[i];
        }
        if (!(std::fabs(sum - 1.0) < 1e-6)) return;
        for (int i = 0; i < kRegimes; ++i) pi_[i] = pi[i];
        entropy_ = entropy;
        health_ = health;
        regime_dirty_ = true;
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
        const Features& f = features_.update(book_, now);
        if (!book_.valid()) {
            out.reason = kReasonBookInvalid;
            return kOk;
        }
        mark_usdt_ = f.microprice;
        const double equity = portfolio_.equity(mark_usdt_);
        const RiskState rs = risk_.on_update(now, equity, pi_[kLiquidation], book_ts_s_, regime_ts_s_);
        if (rs == RiskState::Killed) {
            if (kill_reason_ == kKillNone) kill_reason_ = kKillRisk;
            out.reason = kReasonKilled;
            return kOk;
        }
        if (health_ >= kHealthRed) {
            out.reason = kReasonHealthRed;
            return kOk;
        }
        if (rs == RiskState::Pulled) {
            out.reason = kReasonPulled;
            return kOk;
        }

        const Params& p = *params_;
        RegimeInputs reg;
        const bool fallback = now - regime_ts_s_ > cfg_.regime_fallback_s;
        double sig_max = 0.0, k_min = std::numeric_limits<double>::infinity();
        for (int i = 0; i < kRegimes; ++i) {
            reg.pi[i] = pi_[i];
            sig_max = std::fmax(sig_max, p.sigma_bps[static_cast<std::size_t>(i)]);
            k_min = std::fmin(k_min, p.fill_k[static_cast<std::size_t>(i)]);
        }
        for (int i = 0; i < kRegimes; ++i) {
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

    double hawkes_intensity(std::size_t type) const { return hawkes_.intensity(type); }

private:
    EngineConfig cfg_;
    OrderBook book_;
    FeatureEngine features_;
    Portfolio portfolio_;
    RiskManager risk_;
    Hawkes4 hawkes_;
    std::optional<Params> params_;
    double pi_[kRegimes] = {1.0, 0.0, 0.0};
    double entropy_ = 0.0;
    int health_ = kHealthGreen;
    int kill_reason_ = kKillNone;
    bool book_dirty_ = false;
    bool regime_dirty_ = false;
    double book_ts_s_ = -std::numeric_limits<double>::infinity();
    double regime_ts_s_ = -std::numeric_limits<double>::infinity();
    double last_ts_s_ = 0.0;
    double mark_usdt_ = 0.0;
};

}  // namespace ares
