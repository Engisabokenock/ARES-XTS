// Order book and feature benchmark (M2).
//
//   bench_features            print the table
//   bench_features --check    also exit 1 when book update + features exceeds the
//                             2 µs median budget (registered with ctest in Release)
//
// The stream is synthetic but shaped like BTCUSDT depth: 5000 levels a side on a
// 0.01 tick, 90% of updates within a geometric distance of the touch (mean 20
// ticks) and 10% anywhere in the book, 30% of updates removing a level, and a mid
// that random-walks so levels at the touch are consumed and created. Each op is
// timed on its own (the clock read is included in every row alike); the
// throughput column times the whole run without per-op clock reads.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ares/features.hpp"
#include "ares/orderbook.hpp"
#include "map_orderbook.hpp"

namespace {

constexpr int kSideLevels = 5000;
constexpr std::int64_t kMid0 = 10'000'000;  // ticks of 0.01: 100000.00 USDT
constexpr std::size_t kOps = 2'000'000;
constexpr double kBudgetNs = 2000.0;

struct Op {
    int side;  // 0 bid, 1 ask
    double price;
    double qty;
};

double px(std::int64_t tick) { return static_cast<double>(tick) * 0.01; }

std::vector<Op> initial_book() {
    std::vector<Op> ops;
    for (int d = 0; d < kSideLevels; ++d) {
        ops.push_back({0, px(kMid0 - 1 - d), 1.0 + d % 7});
        ops.push_back({1, px(kMid0 + 1 + d), 1.0 + d % 5});
    }
    return ops;
}

std::vector<Op> stream(std::size_t n) {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::geometric_distribution<int> near(1.0 / 20.0);
    std::uniform_int_distribution<int> far(0, kSideLevels - 1);
    std::vector<Op> ops;
    ops.reserve(n);
    std::int64_t mid = kMid0;  // bids sit below mid, asks above
    while (ops.size() < n) {
        if (u(rng) < 0.02) {
            // The mid moves one tick: the level it crosses leaves one side and opens on the other.
            if (u(rng) < 0.5) {
                ops.push_back({1, px(mid + 1), 0.0});
                ops.push_back({0, px(mid), 0.5 + u(rng)});
                ++mid;
            } else {
                ops.push_back({0, px(mid - 1), 0.0});
                ops.push_back({1, px(mid), 0.5 + u(rng)});
                --mid;
            }
            continue;
        }
        const int side = u(rng) < 0.5 ? 0 : 1;
        const int d = u(rng) < 0.9 ? std::min(near(rng), kSideLevels - 1) : far(rng);
        const std::int64_t tick = side == 0 ? mid - 1 - d : mid + 1 + d;
        const double qty = u(rng) < 0.3 ? 0.0 : 0.001 + 5.0 * u(rng);
        ops.push_back({side, px(tick), qty});
    }
    ops.resize(n);
    return ops;
}

struct Stats {
    double median, p99, mean_ns;
};

Stats summarise(std::vector<double>& ns, double total_ns) {
    std::sort(ns.begin(), ns.end());
    return {ns[ns.size() / 2], ns[ns.size() * 99 / 100], total_ns / static_cast<double>(ns.size())};
}

using Clock = std::chrono::steady_clock;

double elapsed_ns(Clock::time_point a, Clock::time_point b) {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

template <class Book>
void apply(Book& b, const Op& o) {
    if (o.side == 0)
        b.set_bid(o.price, o.qty);
    else
        b.set_ask(o.price, o.qty);
}

// Per-op latency of fn(op), then the same run untimed for throughput.
template <class Setup, class Fn>
Stats run(const std::vector<Op>& ops, Setup setup, Fn fn) {
    std::vector<double> ns(ops.size());
    setup();
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const auto a = Clock::now();
        fn(ops[i], i);
        const auto b = Clock::now();
        ns[i] = elapsed_ns(a, b);
    }
    setup();
    const auto a = Clock::now();
    for (std::size_t i = 0; i < ops.size(); ++i) fn(ops[i], i);
    const auto b = Clock::now();
    return summarise(ns, elapsed_ns(a, b));
}

void row(const char* name, const Stats& s) {
    std::printf("%-34s %10.0f %10.0f %14.1f\n", name, s.median, s.p99, s.mean_ns);
}

}  // namespace

int main(int argc, char** argv) {
    const bool check = argc > 1 && std::strcmp(argv[1], "--check") == 0;
    const auto init = initial_book();
    const auto ops = stream(kOps);
    volatile double sink = 0.0;

    ares_bench::MapOrderBook map_book;
    ares::OrderBook flat_book;
    ares::FeatureEngine fe;

    const auto map_stats = run(
        ops,
        [&] {
            map_book.clear();
            for (const auto& o : init) apply(map_book, o);
        },
        [&](const Op& o, std::size_t) { apply(map_book, o); });
    const auto flat_stats = run(
        ops,
        [&] {
            flat_book.clear();
            for (const auto& o : init) apply(flat_book, o);
        },
        [&](const Op& o, std::size_t) { apply(flat_book, o); });
    // What the features need from the book on every event: the top 10 of each side.
    std::vector<ares::Level> tb, ta;
    const auto map_read_stats = run(
        ops,
        [&] {
            map_book.clear();
            for (const auto& o : init) apply(map_book, o);
        },
        [&](const Op& o, std::size_t) {
            apply(map_book, o);
            sink = sink + map_book.bids(10).front().qty + map_book.asks(10).front().qty;
        });
    const auto flat_read_stats = run(
        ops,
        [&] {
            flat_book.clear();
            for (const auto& o : init) apply(flat_book, o);
        },
        [&](const Op& o, std::size_t) {
            apply(flat_book, o);
            flat_book.bids(10, tb);
            flat_book.asks(10, ta);
            sink = sink + tb.front().qty + ta.front().qty;
        });
    const auto feat_stats = run(
        ops,
        [&] {
            flat_book.clear();
            for (const auto& o : init) apply(flat_book, o);
            fe.reset();
        },
        [&](const Op& o, std::size_t i) {
            apply(flat_book, o);
            sink = sink + fe.update(flat_book, static_cast<double>(i) * 1e-3).ofi;
        });

    // The engine's book: capped at 1000 levels a side (ares::Engine::kBookMaxLevels),
    // which bounds the shift an insert deep in the book pays.
    ares::OrderBook capped_book;
    capped_book.set_max_levels(1000);
    const auto capped_stats = run(
        ops,
        [&] {
            capped_book.clear();
            for (const auto& o : init) apply(capped_book, o);
        },
        [&](const Op& o, std::size_t) { apply(capped_book, o); });
    const auto capped_feat_stats = run(
        ops,
        [&] {
            capped_book.clear();
            for (const auto& o : init) apply(capped_book, o);
            fe.reset();
        },
        [&](const Op& o, std::size_t i) {
            apply(capped_book, o);
            sink = sink + fe.update(capped_book, static_cast<double>(i) * 1e-3).ofi;
        });

    // Both books saw the same stream: they must agree level for level.
    bool equal = map_book.bid_levels() == flat_book.bid_levels() && map_book.ask_levels() == flat_book.ask_levels();
    for (std::size_t s = 0; equal && s < 2; ++s) {
        const auto m = s == 0 ? map_book.bids(flat_book.bid_levels()) : map_book.asks(flat_book.ask_levels());
        const auto f = s == 0 ? flat_book.bids(flat_book.bid_levels()) : flat_book.asks(flat_book.ask_levels());
        for (std::size_t i = 0; equal && i < m.size(); ++i) equal = m[i].price == f[i].price && m[i].qty == f[i].qty;
    }

    std::printf("%zu ops, %zu bid / %zu ask levels at the end\n\n", ops.size(), flat_book.bid_levels(),
                flat_book.ask_levels());
    std::printf("%-34s %10s %10s %14s\n", "", "median ns", "p99 ns", "throughput ns");
    row("std::map book: one level update", map_stats);
    row("flat book: one level update", flat_stats);
    row("std::map book: update + top 10 read", map_read_stats);
    row("flat book: update + top 10 read", flat_read_stats);
    row("flat book update + features", feat_stats);
    row("capped book (1000): one level update", capped_stats);
    row("capped book update + features", capped_feat_stats);
    std::printf("\nbooks identical after the run: %s\n", equal ? "yes" : "NO");
    const double worst_median = std::max(feat_stats.median, capped_feat_stats.median);
    std::printf("budget: book update + features median < %.0f ns: %s\n", kBudgetNs,
                worst_median < kBudgetNs ? "pass" : "FAIL");
    if (check && (!equal || worst_median >= kBudgetNs)) return 1;
    return 0;
}
