#pragma once
// L2 order book: aggregated quantity per price level (Binance spot depth stream).
//
// Each side is one flat sorted array with the best price at the back. Almost all
// updates land near the touch, so an insert or erase moves only the few levels
// in front of it, and reading the top K is a contiguous walk. The previous
// std::map book is kept in engine/bench/map_orderbook.hpp as the benchmark
// baseline and as the reference in the property tests. An optional depth cap
// (set_max_levels) bounds the cost of inserts deep in the book.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

namespace ares {

struct Level {
    double price = 0.0;
    double qty = 0.0;
};

// One side of the book. Better(a, b) means price a is nearer the touch.
template <class Better>
class BookSide {
public:
    void clear() { levels_.clear(); }

    // Keep at most about n levels (0 = unlimited). See OrderBook::set_max_levels.
    void set_max_levels(std::size_t n) {
        max_ = n;
        slack_ = n / 4 + 1;
        if (max_ != 0 && levels_.size() > max_) trim();
    }

    // A quantity of zero (or less) removes the level, as in Binance diffs.
    void set(double price, double qty) {
        // Worst first, best last: elements before the insertion point are worse than price.
        auto it = std::lower_bound(levels_.begin(), levels_.end(), price,
                                   [](const Level& l, double p) { return Better{}(p, l.price); });
        const bool found = it != levels_.end() && it->price == price;
        if (qty <= 0.0) {
            if (found) levels_.erase(it);
        } else if (found) {
            it->qty = qty;
        } else {
            // A new level would rank size - idx from the best: past the cap it is not kept.
            const auto idx = static_cast<std::size_t>(it - levels_.begin());
            if (max_ != 0 && levels_.size() >= max_ && idx <= levels_.size() - max_) return;
            levels_.insert(it, Level{price, qty});
            // Trim the deep end in one batch, so the shift is paid once per slack_ inserts.
            if (max_ != 0 && levels_.size() >= max_ + slack_) trim();
        }
    }

    bool empty() const { return levels_.empty(); }
    std::size_t size() const { return levels_.size(); }
    Level best() const { return levels_.empty() ? Level{} : levels_.back(); }

    // The best n levels, best first, written into out (its capacity is reused).
    void top(std::size_t n, std::vector<Level>& out) const {
        out.clear();
        const std::size_t m = std::min(n, levels_.size());
        for (std::size_t r = 0; r < m; ++r) out.push_back(levels_[levels_.size() - 1 - r]);
    }

    // Resting quantity at exactly this price (0 if the level is absent).
    double qty_at(double price) const {
        auto it = std::lower_bound(levels_.begin(), levels_.end(), price,
                                   [](const Level& l, double p) { return Better{}(p, l.price); });
        return it != levels_.end() && it->price == price ? it->qty : 0.0;
    }

    // Total quantity at prices as good as `price` or better (nearer the touch).
    double depth_at_or_better(double price) const {
        double s = 0.0;
        for (auto it = levels_.rbegin(); it != levels_.rend() && !Better{}(price, it->price); ++it) s += it->qty;
        return s;
    }

    template <class Sweep>
    Sweep sweep(double qty) const {
        Sweep s;
        for (auto it = levels_.rbegin(); it != levels_.rend() && s.filled < qty; ++it) {
            const double take = std::min(qty - s.filled, it->qty);
            s.filled += take;
            s.notional += take * it->price;
        }
        return s;
    }

private:
    void trim() {
        levels_.erase(levels_.begin(), levels_.begin() + static_cast<std::ptrdiff_t>(levels_.size() - max_));
    }

    std::vector<Level> levels_;
    std::size_t max_ = 0, slack_ = 1;
};

class OrderBook {
public:
    struct Sweep {
        double filled = 0.0;
        double notional = 0.0;
        double avg_price() const { return filled > 0.0 ? notional / filled : 0.0; }
    };

    void clear() {
        bids_.clear();
        asks_.clear();
    }
    void clear_bids() { bids_.clear(); }
    void clear_asks() { asks_.clear(); }

    // Depth cap per side (0, the default, keeps everything). A new level ranked past
    // n from the touch is not stored, and the deep end is trimmed back to n in
    // batches, so a side holds n to n + n/4 levels. This bounds the cost of an
    // insert far from the touch. The best n levels are exact except after levels
    // above them are removed: a level that was dropped is unknown until the
    // exchange updates it again. Keep n far above anything read from the book.
    void set_max_levels(std::size_t n) {
        bids_.set_max_levels(n);
        asks_.set_max_levels(n);
    }

    // A quantity of zero (or less) removes the level, as in Binance diffs. A
    // non-finite price or quantity is ignored: it has no place in a sorted side.
    void set_bid(double price, double qty) {
        if (std::isfinite(price) && std::isfinite(qty)) bids_.set(price, qty);
    }
    void set_ask(double price, double qty) {
        if (std::isfinite(price) && std::isfinite(qty)) asks_.set(price, qty);
    }

    // Valid means both sides present and not crossed or locked.
    bool valid() const { return !bids_.empty() && !asks_.empty() && bids_.best().price < asks_.best().price; }

    Level best_bid() const { return bids_.best(); }
    Level best_ask() const { return asks_.best(); }
    double mid() const { return 0.5 * (best_bid().price + best_ask().price); }
    double spread() const { return best_ask().price - best_bid().price; }

    std::vector<Level> bids(std::size_t n) const {
        std::vector<Level> out;
        bids_.top(n, out);
        return out;
    }
    std::vector<Level> asks(std::size_t n) const {
        std::vector<Level> out;
        asks_.top(n, out);
        return out;
    }
    // Allocation-free forms for the hot path.
    void bids(std::size_t n, std::vector<Level>& out) const { bids_.top(n, out); }
    void asks(std::size_t n, std::vector<Level>& out) const { asks_.top(n, out); }
    std::size_t bid_levels() const { return bids_.size(); }
    std::size_t ask_levels() const { return asks_.size(); }

    double bid_qty_at(double price) const { return bids_.qty_at(price); }
    double ask_qty_at(double price) const { return asks_.qty_at(price); }
    // Bids priced at or above `price`; asks priced at or below it.
    double bid_depth_at_or_above(double price) const { return bids_.depth_at_or_better(price); }
    double ask_depth_at_or_below(double price) const { return asks_.depth_at_or_better(price); }

    // Walk the book as an aggressive order would: a market sell consumes bids.
    Sweep sweep_bids(double qty) const { return bids_.sweep<Sweep>(qty); }
    Sweep sweep_asks(double qty) const { return asks_.sweep<Sweep>(qty); }

private:
    BookSide<std::greater<double>> bids_;
    BookSide<std::less<double>> asks_;
};

}  // namespace ares
