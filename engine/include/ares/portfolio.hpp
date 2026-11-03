#pragma once
// Inventory, average entry, realised PnL and fees (average-cost accounting).

#include <cmath>

namespace ares {

enum class Side { Buy, Sell };

class Portfolio {
public:
    explicit Portfolio(double start_cash_usdt = 0.0) : start_cash_(start_cash_usdt), cash_(start_cash_usdt) {}

    // fee_usdt is the fee charged for this fill (exchanges report it per fill).
    void on_fill(Side side, double price_usdt, double qty_btc, double fee_usdt) {
        if (qty_btc <= 0.0) return;
        const double dq = side == Side::Buy ? qty_btc : -qty_btc;
        fees_ += fee_usdt;
        cash_ -= dq * price_usdt + fee_usdt;

        if (q_ == 0.0 || (q_ > 0.0) == (dq > 0.0)) {
            avg_entry_ = (avg_entry_ * std::fabs(q_) + price_usdt * qty_btc) / (std::fabs(q_) + qty_btc);
            q_ += dq;
            return;
        }
        // Reducing or flipping the position.
        const double closing = std::fmin(qty_btc, std::fabs(q_));
        realized_ += closing * (price_usdt - avg_entry_) * (q_ > 0.0 ? 1.0 : -1.0);
        const double before = q_;
        q_ += dq;
        if (std::fabs(q_) < 1e-12) {
            q_ = 0.0;
            avg_entry_ = 0.0;
        } else if ((before > 0.0) != (q_ > 0.0)) {
            avg_entry_ = price_usdt;  // flipped: the remainder opened at this price
        }
    }

    double inventory() const { return q_; }            // BTC
    double avg_entry() const { return avg_entry_; }    // USDT
    double cash() const { return cash_; }              // USDT
    double fees() const { return fees_; }              // USDT
    double realized_pnl() const { return realized_; }  // USDT, before fees
    double unrealized_pnl(double mark_usdt) const { return q_ * (mark_usdt - avg_entry_); }
    double equity(double mark_usdt) const { return cash_ + q_ * mark_usdt; }
    double pnl(double mark_usdt) const { return equity(mark_usdt) - start_cash_; }  // USDT, after fees

private:
    double start_cash_ = 0.0;
    double cash_ = 0.0;
    double q_ = 0.0;
    double avg_entry_ = 0.0;
    double realized_ = 0.0;
    double fees_ = 0.0;
};

}  // namespace ares
