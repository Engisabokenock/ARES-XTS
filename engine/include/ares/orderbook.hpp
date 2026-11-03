#pragma once
// L2 order book: aggregated quantity per price level (Binance spot depth stream).

#include <cstddef>
#include <functional>
#include <map>
#include <vector>

namespace ares {

struct Level {
    double price = 0.0;
    double qty = 0.0;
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

    // A quantity of zero (or less) removes the level, as in Binance diffs.
    void set_bid(double price, double qty) { set(bids_, price, qty); }
    void set_ask(double price, double qty) { set(asks_, price, qty); }

    // Valid means both sides present and not crossed or locked.
    bool valid() const { return !bids_.empty() && !asks_.empty() && bids_.begin()->first < asks_.begin()->first; }

    Level best_bid() const { return bids_.empty() ? Level{} : Level{bids_.begin()->first, bids_.begin()->second}; }
    Level best_ask() const { return asks_.empty() ? Level{} : Level{asks_.begin()->first, asks_.begin()->second}; }
    double mid() const { return 0.5 * (best_bid().price + best_ask().price); }
    double spread() const { return best_ask().price - best_bid().price; }

    std::vector<Level> bids(std::size_t n) const { return top(bids_, n); }
    std::vector<Level> asks(std::size_t n) const { return top(asks_, n); }
    std::size_t bid_levels() const { return bids_.size(); }
    std::size_t ask_levels() const { return asks_.size(); }

    // Walk the book as an aggressive order would: a market sell consumes bids.
    Sweep sweep_bids(double qty) const { return sweep(bids_, qty); }
    Sweep sweep_asks(double qty) const { return sweep(asks_, qty); }

private:
    template <class Map>
    static void set(Map& m, double price, double qty) {
        if (qty <= 0.0) {
            m.erase(price);
        } else {
            m[price] = qty;
        }
    }

    template <class Map>
    static std::vector<Level> top(const Map& m, std::size_t n) {
        std::vector<Level> out;
        out.reserve(n < m.size() ? n : m.size());
        for (auto it = m.begin(); it != m.end() && out.size() < n; ++it) out.push_back({it->first, it->second});
        return out;
    }

    template <class Map>
    static Sweep sweep(const Map& m, double qty) {
        Sweep s;
        for (auto it = m.begin(); it != m.end() && s.filled < qty; ++it) {
            const double take = (qty - s.filled) < it->second ? (qty - s.filled) : it->second;
            s.filled += take;
            s.notional += take * it->first;
        }
        return s;
    }

    std::map<double, double, std::greater<double>> bids_;
    std::map<double, double> asks_;
};

}  // namespace ares
