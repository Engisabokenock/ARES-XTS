#pragma once
// Microstructure features on L2 data (README section 4): multi-level order-flow
// imbalance, microprice, depth imbalance and EWMA volatility.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "ares/orderbook.hpp"

namespace ares {

// Order flow on one side of the book, matched price by price: a price present in
// both views contributes v - v_prev, a new price +v, a vanished price -v_prev.
// Comparing by rank instead counts resting volume as new flow whenever a level is
// inserted or removed above it.
//
// prev and curr are the top `k` levels, best first; better(a, b) means price a is
// nearer the touch. A view holding k levels hides everything past its last price,
// so the walk stops at the first price either view cannot see: a level pushed out
// of view is not a cancel. Prices are exact: both views hold the book's own keys,
// parsed from the exchange's decimal strings. w[r] weights the r-th price walked
// (at most 2k). Equal-price levels within a view do not occur (map keys).
template <class Better>
double side_flow(const std::vector<Level>& prev, const std::vector<Level>& curr, std::size_t k,
                 const std::vector<double>& w, Better better) {
    const auto visible = [&](const std::vector<Level>& v, double p) {
        return v.size() < k || v.empty() || !better(v.back().price, p);
    };
    double flow = 0.0;
    std::size_t i = 0, j = 0, r = 0;
    while (i < prev.size() || j < curr.size()) {
        double p = 0.0, dv = 0.0;
        if (j == curr.size() || (i < prev.size() && better(prev[i].price, curr[j].price))) {
            p = prev[i].price;
            dv = -prev[i++].qty;
        } else if (i == prev.size() || better(curr[j].price, prev[i].price)) {
            p = curr[j].price;
            dv = curr[j++].qty;
        } else {
            p = curr[j].price;
            dv = curr[j++].qty - prev[i++].qty;
        }
        if (!visible(prev, p) || !visible(curr, p)) break;
        flow += w[r++] * dv;
    }
    return flow;
}

inline double bid_flow(const std::vector<Level>& prev, const std::vector<Level>& curr, std::size_t k,
                       const std::vector<double>& w) {
    return side_flow(prev, curr, k, w, [](double a, double b) { return a > b; });
}

inline double ask_flow(const std::vector<Level>& prev, const std::vector<Level>& curr, std::size_t k,
                       const std::vector<double>& w) {
    return side_flow(prev, curr, k, w, [](double a, double b) { return a < b; });
}

// First-order microprice: each side weighted by the opposite queue.
inline double microprice(double p_bid, double q_bid, double p_ask, double q_ask) {
    const double d = q_bid + q_ask;
    return d > 0.0 ? (p_bid * q_ask + p_ask * q_bid) / d : 0.5 * (p_bid + p_ask);
}

// Depth imbalance over the given levels, in [-1, 1].
inline double depth_imbalance(const std::vector<Level>& bids, const std::vector<Level>& asks) {
    double vb = 0.0, va = 0.0;
    for (const auto& l : bids) vb += l.qty;
    for (const auto& l : asks) va += l.qty;
    const double d = vb + va;
    return d > 0.0 ? (vb - va) / d : 0.0;
}

// EWMA weight for an irregular time step with the given half-life.
inline double ewma_alpha(double dt, double halflife) {
    if (halflife <= 0.0) return 1.0;
    return 1.0 - std::exp(-dt * std::log(2.0) / halflife);
}

struct FeatureConfig {
    std::size_t levels = 10;            // K levels of each side seen by the OFI
    double ofi_level_decay = 0.7;       // w_r ∝ decay^r by rank of the price walked; w_0..w_{K-1} sum to 1
    double ofi_norm_halflife_s = 30.0;  // EWMA of |OFI| used for normalisation
    double vol_halflife_s = 60.0;       // EWMA of squared microprice log-returns
    std::size_t imbalance_levels = 5;
};

struct Features {
    double ofi = 0.0;         // weighted multi-level OFI, base-asset units
    double ofi_norm = 0.0;    // ofi / EWMA(|ofi|), scale-free
    double microprice = 0.0;  // USDT
    double imbalance = 0.0;   // [-1, 1]
    double var_rate = 0.0;    // EWMA of r^2 / dt, (log-return)^2 per second
    double sigma = 0.0;       // microprice * sqrt(var_rate): USDT per sqrt(second)
    bool ready = false;       // false until two valid book states have been seen
};

class FeatureEngine {
public:
    explicit FeatureEngine(FeatureConfig cfg = {}) : cfg_(cfg) {
        // Two views of K levels can show up to 2K distinct prices.
        w_.resize(2 * cfg_.levels);
        double total = 0.0, w = 1.0;
        for (std::size_t r = 0; r < w_.size(); ++r, w *= cfg_.ofi_level_decay) {
            w_[r] = w;
            if (r < cfg_.levels) total += w;
        }
        for (auto& x : w_) x /= total;
    }

    void reset() {
        has_prev_ = has_norm_ = has_var_ = false;
        abs_ofi_ewma_ = 0.0;
        f_ = Features{};
    }

    const Features& last() const { return f_; }
    const std::vector<double>& level_weights() const { return w_; }

    // O(levels) per book event: a merge of two sorted views per side.
    const Features& update(const OrderBook& book, double t_sec) {
        if (!book.valid()) {
            f_.ready = false;
            return f_;
        }
        const auto bids = book.bids(cfg_.levels);
        const auto asks = book.asks(cfg_.levels);
        const Level bb = bids.front(), ba = asks.front();
        const double mp = microprice(bb.price, bb.qty, ba.price, ba.qty);
        f_.microprice = mp;
        f_.imbalance = depth_imbalance(book.bids(cfg_.imbalance_levels), book.asks(cfg_.imbalance_levels));

        if (has_prev_) {
            const double dt = std::max(t_sec - prev_t_, 1e-6);
            const double ofi =
                bid_flow(prev_bids_, bids, cfg_.levels, w_) - ask_flow(prev_asks_, asks, cfg_.levels, w_);
            f_.ofi = ofi;
            const double a_norm = ewma_alpha(dt, cfg_.ofi_norm_halflife_s);
            abs_ofi_ewma_ = has_norm_ ? abs_ofi_ewma_ + a_norm * (std::fabs(ofi) - abs_ofi_ewma_) : std::fabs(ofi);
            has_norm_ = true;
            f_.ofi_norm = abs_ofi_ewma_ > 0.0 ? ofi / abs_ofi_ewma_ : 0.0;

            const double r = std::log(mp / prev_mp_);
            const double inst = r * r / dt;
            const double a_vol = ewma_alpha(dt, cfg_.vol_halflife_s);
            f_.var_rate = has_var_ ? f_.var_rate + a_vol * (inst - f_.var_rate) : inst;
            has_var_ = true;
            f_.sigma = mp * std::sqrt(f_.var_rate);
            f_.ready = true;
        }
        prev_bids_ = bids;
        prev_asks_ = asks;
        prev_t_ = t_sec;
        prev_mp_ = mp;
        has_prev_ = true;
        return f_;
    }

private:
    FeatureConfig cfg_;
    std::vector<double> w_;
    std::vector<Level> prev_bids_, prev_asks_;
    double prev_t_ = 0.0, prev_mp_ = 0.0, abs_ofi_ewma_ = 0.0;
    bool has_prev_ = false, has_norm_ = false, has_var_ = false;
    Features f_;
};

}  // namespace ares
