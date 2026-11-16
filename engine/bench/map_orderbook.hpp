#pragma once
// The original std::map order book, kept as the benchmark baseline and as the
// reference the flat-array ares::OrderBook is checked against in the property tests.

#include <cstddef>
#include <functional>
#include <map>
#include <vector>

#include "ares/orderbook.hpp"

namespace ares_bench {

class MapOrderBook {
public:
    void clear() {
        bids_.clear();
        asks_.clear();
    }

    void set_bid(double price, double qty) { set(bids_, price, qty); }
    void set_ask(double price, double qty) { set(asks_, price, qty); }

    bool valid() const { return !bids_.empty() && !asks_.empty() && bids_.begin()->first < asks_.begin()->first; }

    std::vector<ares::Level> bids(std::size_t n) const { return top(bids_, n); }
    std::vector<ares::Level> asks(std::size_t n) const { return top(asks_, n); }
    std::size_t bid_levels() const { return bids_.size(); }
    std::size_t ask_levels() const { return asks_.size(); }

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
    static std::vector<ares::Level> top(const Map& m, std::size_t n) {
        std::vector<ares::Level> out;
        out.reserve(n < m.size() ? n : m.size());
        for (auto it = m.begin(); it != m.end() && out.size() < n; ++it) out.push_back({it->first, it->second});
        return out;
    }

    std::map<double, double, std::greater<double>> bids_;
    std::map<double, double> asks_;
};

}  // namespace ares_bench
