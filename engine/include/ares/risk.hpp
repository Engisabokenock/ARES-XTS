#pragma once
// Risk manager (README section 13). Checked twice: before every order and on
// every price update, even when no order is sent. Limits come from the
// parameter file and config; there are no default values here.
//
// It also owns the model-health ladder's hard rungs (README section 15): red
// pulls every quote, stop kills. Any state other than Ok means "cancel every
// resting quote" (cancel_all_required); a kill additionally flattens the
// inventory with one market order (flatten_order), which bypasses every other
// check because it only ever reduces risk.

#include <cmath>
#include <deque>
#include <string>

#include "ares/portfolio.hpp"

namespace ares {

struct RiskLimits {
    double q_max = 0.0;         // BTC
    double max_notional = 0.0;  // USDT
    double daily_loss = 0.0;    // USDT
    double max_drawdown = 0.0;  // fraction of peak equity
    int max_orders_per_min = 0;
    double pull_threshold = 0.0;  // pi(liquidation)
    double stale_s = 0.0;         // book or regime older than this pulls quotes
};

enum class RiskState { Ok, Pulled, Killed };
enum class Verdict { Approve, Reject };
enum class PullCause { None, Liquidation, Stale, HealthRed };

// Model-health level from Python (0 green, 1 amber, 2 red, 3 stop).
enum HealthLevel : int { kHealthGreen = 0, kHealthAmber = 1, kHealthRed = 2, kHealthStop = 3 };

// A market order that flattens the inventory: side and size, or none.
struct FlattenOrder {
    bool send = false;
    Side side = Side::Sell;
    double qty_btc = 0.0;
};

class RiskManager {
public:
    RiskManager(RiskLimits limits, double start_equity_usdt)
        : lim_(limits), day_start_equity_(start_equity_usdt), peak_equity_(start_equity_usdt) {}

    // Continuous monitoring. Kills latch until resume(); pulls clear by themselves.
    // health: the model-health level; red pulls, stop kills (latched like any kill).
    RiskState on_update(double now_s, double equity_usdt, double pi_liquidation, double book_ts_s, double regime_ts_s,
                        int health = kHealthGreen) {
        if (equity_usdt > peak_equity_) peak_equity_ = equity_usdt;
        if (state_ != RiskState::Killed) {
            if (health >= kHealthStop) {
                kill("model health stop");
            } else if (equity_usdt - day_start_equity_ <= -lim_.daily_loss) {
                kill("daily loss limit");
            } else if (peak_equity_ > 0.0 && (peak_equity_ - equity_usdt) / peak_equity_ >= lim_.max_drawdown) {
                kill("drawdown limit");
            }
        }
        if (state_ == RiskState::Killed) {
            cause_ = PullCause::None;
            return state_;
        }

        const bool stale = now_s - book_ts_s > lim_.stale_s || now_s - regime_ts_s > lim_.stale_s;
        if (health >= kHealthRed) {
            pull(PullCause::HealthRed, "model health red");
        } else if (pi_liquidation > lim_.pull_threshold) {
            pull(PullCause::Liquidation, "liquidation regime");
        } else if (stale) {
            pull(PullCause::Stale, "stale data");
        } else {
            state_ = RiskState::Ok;
            cause_ = PullCause::None;
            reason_.clear();
        }
        return state_;
    }

    // Cancel-all path: whenever the state is not Ok, no quote may rest on the book.
    bool cancel_all_required() const { return state_ != RiskState::Ok; }

    // Kill-switch flattening: one market order taking the inventory to zero (rounded
    // down to the lot). Only while killed; reduces risk, so no other check applies.
    FlattenOrder flatten_order(double q_now_btc, double lot_btc) const {
        FlattenOrder f;
        if (state_ != RiskState::Killed || !(lot_btc > 0.0)) return f;
        const double qty = std::floor(std::fabs(q_now_btc) / lot_btc + 1e-9) * lot_btc;
        if (!(qty > 0.0)) return f;
        f.send = true;
        f.side = q_now_btc > 0.0 ? Side::Sell : Side::Buy;
        f.qty_btc = qty;
        return f;
    }

    // Inventory and notional limits only; no rate accounting. Used when deciding quotes.
    Verdict check_limits(Side side, double price_usdt, double qty_btc, double q_now_btc) const {
        const double q_new = q_now_btc + (side == Side::Buy ? qty_btc : -qty_btc);
        if (reduces(q_now_btc, q_new, qty_btc)) return Verdict::Approve;
        if (state_ != RiskState::Ok) return Verdict::Reject;
        if (qty_btc <= 0.0 || price_usdt <= 0.0) return Verdict::Reject;
        if (std::fabs(q_new) > lim_.q_max + 1e-12) return Verdict::Reject;
        if (std::fabs(q_new) * price_usdt > lim_.max_notional) return Verdict::Reject;
        return Verdict::Approve;
    }

    // Pre-trade check for an order actually being sent: limits plus the order-rate window.
    // An order that reduces |q| is always allowed: reducing risk must never be blocked by a
    // risk rule (this is how flattening works).
    Verdict check_order(double now_s, Side side, double price_usdt, double qty_btc, double q_now_btc) {
        const double q_new = q_now_btc + (side == Side::Buy ? qty_btc : -qty_btc);
        if (reduces(q_now_btc, q_new, qty_btc)) return Verdict::Approve;
        if (check_limits(side, price_usdt, qty_btc, q_now_btc) == Verdict::Reject) return Verdict::Reject;
        while (!orders_.empty() && now_s - orders_.front() >= 60.0) orders_.pop_front();
        if (static_cast<int>(orders_.size()) >= lim_.max_orders_per_min) return Verdict::Reject;
        orders_.push_back(now_s);
        return Verdict::Approve;
    }

    void kill(const std::string& reason) {
        state_ = RiskState::Killed;
        cause_ = PullCause::None;
        reason_ = reason;
    }

    // Only a human resumes after a kill (dashboard).
    void resume(double equity_usdt) {
        state_ = RiskState::Ok;
        cause_ = PullCause::None;
        reason_.clear();
        peak_equity_ = equity_usdt;
    }

    void new_day(double equity_usdt) { day_start_equity_ = equity_usdt; }

    // New limits from a reloaded parameter file; state (kill, peak, day start) is kept.
    void set_limits(const RiskLimits& limits) { lim_ = limits; }

    RiskState state() const { return state_; }
    PullCause pull_cause() const { return cause_; }
    bool killed() const { return state_ == RiskState::Killed; }
    const std::string& reason() const { return reason_; }
    const RiskLimits& limits() const { return lim_; }
    double peak_equity() const { return peak_equity_; }

private:
    void pull(PullCause cause, const char* reason) {
        state_ = RiskState::Pulled;
        cause_ = cause;
        reason_ = reason;
    }

    // The new inventory lies between zero and the current one (no flip).
    static bool reduces(double q_now, double q_new, double qty) {
        return qty > 0.0 &&
               ((q_now > 0.0 && q_new >= -1e-12 && q_new < q_now) || (q_now < 0.0 && q_new <= 1e-12 && q_new > q_now));
    }

    RiskLimits lim_;
    double day_start_equity_;
    double peak_equity_;
    RiskState state_ = RiskState::Ok;
    PullCause cause_ = PullCause::None;
    std::string reason_;
    std::deque<double> orders_;
};

}  // namespace ares
