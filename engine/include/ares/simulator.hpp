#pragma once
// Market-making simulator (README section 17): a simulated exchange replaying
// recorded L2 data and trades, and the backtest runner that wires the engine,
// the quote manager and the exchange together for one recorded day.
//
// Exchange model
//   latency      an order or cancel sent at t takes effect at t + place/cancel
//                latency; every acknowledgement, fill and cancel confirmation
//                reaches the strategy report latency after it happens. Until a
//                cancel lands, the order can still fill (stale-quote risk).
//   post-only    a limit order that would cross the book when it arrives is
//                rejected (Binance LIMIT_MAKER), never executed as a taker.
//   rate limit   at most exchange_orders_per_10s orders accepted per rolling 10 s
//                (cancels are free); excess orders are rejected.
//   queue        an order joins the back of its price level: the visible volume
//                there when it arrives is ahead of it. Trades at its price consume
//                that queue first (FIFO); volume that leaves the level otherwise
//                (cancels) is taken proportionally from the whole queue, so the
//                order moves up by its share. New volume joins behind it.
//   fills        trade at the order's price: what is left of the trade after the
//                queue ahead is consumed (partial fills); trade through the price:
//                the order would have been hit first, filled up to the trade's
//                size; book crossing the price: filled up to the crossing volume.
//                Our orders do not change the recorded market (no impact).
//   fees         maker fee on resting fills, taker fee on market orders, charged
//                per fill on its notional (a negative rate is a rebate).
//   fill mid     each fill records the market mid just before the event that
//                filled it (for a book crossing, the book before the move), so
//                the move that filled us counts as adverse selection, not as
//                spread captured.
//   market       a market order sweeps the recorded book at its arrival.
//
// The account the exchange keeps is the truth for PnL; the engine learns about
// fills only through reports, report latency later.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

#include "ares/config.hpp"
#include "ares/engine.hpp"
#include "ares/json.hpp"
#include "ares/orderbook.hpp"
#include "ares/params.hpp"
#include "ares/portfolio.hpp"
#include "ares/quote_manager.hpp"
#include "ares/trader.hpp"

namespace ares {

constexpr int kSimSchema = 1;

struct SimConfig {
    double place_latency_s = 0.0;
    double cancel_latency_s = 0.0;
    double report_latency_s = 0.0;
    double decision_interval_s = 0.0;
    int exchange_orders_per_10s = 50;
    bool flatten_on_kill = true;
    double equity_sample_s = 1.0;
};

inline SimConfig parse_sim_config(const json::Value& root) {
    using namespace cfg_detail;
    if (integer(root, "", "schema", 0, 1000) != kSimSchema) throw ConfigError("schema: unsupported version");
    SimConfig c;
    c.place_latency_s = num(root, "", "place_latency_ms", 0, 60000) * 1e-3;
    c.cancel_latency_s = num(root, "", "cancel_latency_ms", 0, 60000) * 1e-3;
    c.report_latency_s = num(root, "", "report_latency_ms", 0, 60000) * 1e-3;
    c.decision_interval_s = num(root, "", "decision_interval_ms", 0, 60000) * 1e-3;
    c.exchange_orders_per_10s = integer(root, "", "exchange_orders_per_10s", 1, 1000000);
    c.flatten_on_kill = boolean(root, "", "flatten_on_kill");
    c.equity_sample_s = num(root, "", "equity_sample_ms", 0, kInf, true) * 1e-3;
    for (const auto& kv : root.as_object()) {
        static const char* known[] = {"schema",
                                      "place_latency_ms",
                                      "cancel_latency_ms",
                                      "report_latency_ms",
                                      "decision_interval_ms",
                                      "exchange_orders_per_10s",
                                      "flatten_on_kill",
                                      "equity_sample_ms"};
        if (std::none_of(std::begin(known), std::end(known), [&](const char* k) { return kv.first == k; }))
            throw ConfigError(kv.first + ": unknown setting");
    }
    return c;
}

enum FillCause : int { kFillAtPrice = 0, kFillThrough = 1, kFillBookCross = 2, kFillMarket = 3 };
enum Liquidity : int { kMaker = 0, kTaker = 1 };

struct ExecFill {
    double t_s = 0.0;        // seconds since the first event of the run
    std::int64_t ts_ns = 0;  // exchange time, set by the runner
    std::int64_t order_id = 0;
    Side side = Side::Buy;
    double px_usdt = 0.0;
    double qty_btc = 0.0;
    double fee_usdt = 0.0;
    double mid_usdt = 0.0;
    double limit_px_usdt = 0.0;
    double queue_ahead_btc = 0.0;
    int liquidity = kMaker;
    int cause = kFillAtPrice;
    int regime = 0;
};

enum class ReportType { Ack, Reject, Fill, Cancelled, CancelReject, MarketDone };
enum class RejectReason { None, PostOnly, RateLimit, NoLiquidity };

struct Report {
    double t_s = 0.0;  // when the strategy receives it
    ReportType type = ReportType::Ack;
    std::int64_t order_id = 0;
    Side side = Side::Buy;
    double px_usdt = 0.0;
    double qty_btc = 0.0;
    double fee_usdt = 0.0;
    RejectReason reject = RejectReason::None;
};

// One level of a depth message: side 0 bid, 1 ask; qty 0 removes the level.
struct DepthLevel {
    int side = 0;
    double px_usdt = 0.0;
    double qty_btc = 0.0;
};

class ExchangeSim {
public:
    ExchangeSim(SimConfig cfg, double maker_fee_rate, double taker_fee_rate, double start_cash_usdt)
        : cfg_(cfg), maker_fee_(maker_fee_rate), taker_fee_(taker_fee_rate), account_(start_cash_usdt) {}

    // ---- strategy -> exchange (sent at t, effective after the latency)
    std::int64_t send_limit(double t, Side side, double px, double qty) {
        return send_limit(t, next_id_, side, px, qty);
    }
    // With the strategy's own order id (the runner's Trader numbers its orders).
    std::int64_t send_limit(double t, std::int64_t id, Side side, double px, double qty) {
        next_id_ = std::max(next_id_, id + 1);
        push(Pending{t + cfg_.place_latency_s, seq_++, PendingKind::Limit, id, side, px, qty});
        return id;
    }
    void send_cancel(double t, std::int64_t id) {
        push(Pending{t + cfg_.cancel_latency_s, seq_++, PendingKind::Cancel, id, Side::Buy, 0.0, 0.0});
    }
    std::int64_t send_market(double t, Side side, double qty) { return send_market(t, next_id_, side, qty); }
    std::int64_t send_market(double t, std::int64_t id, Side side, double qty) {
        next_id_ = std::max(next_id_, id + 1);
        push(Pending{t + cfg_.place_latency_s, seq_++, PendingKind::Market, id, side, 0.0, qty});
        return id;
    }

    // Orders and cancels that reach the exchange at or before t take effect, in arrival order.
    void advance(double t) {
        while (!pending_.empty() && pending_.top().t <= t) {
            const Pending p = pending_.top();
            pending_.pop();
            switch (p.kind) {
                case PendingKind::Limit:
                    arrive_limit(p);
                    break;
                case PendingKind::Cancel:
                    arrive_cancel(p);
                    break;
                case PendingKind::Market:
                    arrive_market(p);
                    break;
            }
        }
    }

    // ---- market data (call advance(t) first)
    void on_depth(double t, bool replace, const std::vector<DepthLevel>& levels) {
        const double mid_before = book_.valid() ? book_.mid() : last_mid_;
        // Visible volume at each resting order's price before the message.
        before_.resize(orders_.size());
        for (std::size_t i = 0; i < orders_.size(); ++i) before_[i] = level_qty(orders_[i]);
        if (replace) book_.clear();
        for (const auto& l : levels) {
            if (l.side == 0)
                book_.set_bid(l.px_usdt, l.qty_btc);
            else
                book_.set_ask(l.px_usdt, l.qty_btc);
        }
        for (std::size_t i = 0; i < orders_.size(); ++i) {
            SimOrder& o = orders_[i];
            const double v_before = before_[i];
            const double v_after = level_qty(o);
            // Volume still resting there before this message, net of trades already seen.
            const double resting = std::max(0.0, v_before - o.traded_at_level);
            const double cancelled = std::max(0.0, resting - v_after);
            if (cancelled > 0.0 && resting > 0.0) o.queue_ahead *= 1.0 - cancelled / resting;
            o.queue_ahead = std::clamp(o.queue_ahead, 0.0, v_after);
            o.traded_at_level = 0.0;
        }
        // The opposite side moved onto a resting order's price: it would have traded with us.
        for (std::size_t i = 0; i < orders_.size(); ++i) {
            SimOrder& o = orders_[i];
            const double crossing =
                o.side == Side::Buy ? book_.ask_depth_at_or_below(o.px) : book_.bid_depth_at_or_above(o.px);
            if (crossing > 0.0) fill(o, t, std::min(o.remaining, crossing), o.px, kFillBookCross, kMaker, mid_before);
        }
        sweep_done();
    }

    // aggressor +1: a buyer lifted asks (our sells can fill); -1: a seller hit bids.
    void on_trade(double t, int aggressor, double px, double qty) {
        const Side resting = aggressor > 0 ? Side::Sell : Side::Buy;
        for (auto& o : orders_) {
            if (o.side != resting || o.remaining <= 0.0) continue;
            const bool through = resting == Side::Buy ? o.px > px : o.px < px;
            if (through) {
                fill(o, t, std::min(o.remaining, qty), o.px, kFillThrough, kMaker);
            } else if (o.px == px) {
                const double consumed = std::min(o.queue_ahead, qty);
                o.queue_ahead -= consumed;
                o.traded_at_level += qty;
                const double left = qty - consumed;
                if (left > 0.0) fill(o, t, std::min(o.remaining, left), o.px, kFillAtPrice, kMaker);
            }
        }
        sweep_done();
    }

    void set_regime_hint(int regime) { regime_ = regime; }

    // ---- outputs
    // Reports due at or before t, in order (they are produced in time order).
    template <class F>
    void deliver(double t, F&& f) {
        while (!reports_.empty() && reports_.front().t_s <= t) {
            const Report r = reports_.front();
            reports_.pop_front();
            f(r);
        }
    }
    // At most max_n due reports (the rest stay queued for the next call).
    template <class F>
    void deliver_some(double t, std::size_t max_n, F&& f) {
        while (max_n > 0 && !reports_.empty() && reports_.front().t_s <= t) {
            const Report r = reports_.front();
            reports_.pop_front();
            f(r);
            --max_n;
        }
    }
    std::vector<ExecFill>& new_fills() { return fills_; }

    const OrderBook& book() const { return book_; }
    const Portfolio& account() const { return account_; }
    double mid() const { return last_mid_; }
    double refresh_mid() {
        if (book_.valid()) last_mid_ = book_.mid();
        return last_mid_;
    }
    std::int64_t post_only_rejects() const { return n_post_only_; }
    std::int64_t rate_limited() const { return n_rate_limited_; }
    std::size_t resting_orders() const { return orders_.size(); }
    // Resting order by id (nullptr if not resting): for tests.
    struct OrderView {
        double px, remaining, queue_ahead;
    };
    bool order(std::int64_t id, OrderView& out) const {
        for (const auto& o : orders_)
            if (o.id == id) {
                out = OrderView{o.px, o.remaining, o.queue_ahead};
                return true;
            }
        return false;
    }

private:
    enum class PendingKind { Limit, Cancel, Market };
    struct Pending {
        double t;
        std::uint64_t seq;
        PendingKind kind;
        std::int64_t id;
        Side side;
        double px;
        double qty;
    };
    struct Later {
        bool operator()(const Pending& a, const Pending& b) const { return a.t != b.t ? a.t > b.t : a.seq > b.seq; }
    };
    struct SimOrder {
        std::int64_t id;
        Side side;
        double px;
        double qty;
        double remaining;
        double queue_ahead;
        double traded_at_level;  // trade volume at this price since the last depth message
    };

    void push(const Pending& p) { pending_.push(p); }

    void report(double t_exchange, ReportType type, std::int64_t id, Side side, double px = 0.0, double qty = 0.0,
                double fee = 0.0, RejectReason why = RejectReason::None) {
        reports_.push_back(Report{t_exchange + cfg_.report_latency_s, type, id, side, px, qty, fee, why});
    }

    bool rate_ok(double t) {
        while (!accepted_.empty() && t - accepted_.front() >= 10.0) accepted_.pop_front();
        if (static_cast<int>(accepted_.size()) >= cfg_.exchange_orders_per_10s) return false;
        accepted_.push_back(t);
        return true;
    }

    double level_qty(const SimOrder& o) const {
        return o.side == Side::Buy ? book_.bid_qty_at(o.px) : book_.ask_qty_at(o.px);
    }

    void arrive_limit(const Pending& p) {
        if (!rate_ok(p.t)) {
            ++n_rate_limited_;
            report(p.t, ReportType::Reject, p.id, p.side, p.px, p.qty, 0.0, RejectReason::RateLimit);
            return;
        }
        const bool crosses = p.side == Side::Buy ? (book_.ask_levels() > 0 && p.px >= book_.best_ask().price)
                                                 : (book_.bid_levels() > 0 && p.px <= book_.best_bid().price);
        if (crosses) {
            ++n_post_only_;
            report(p.t, ReportType::Reject, p.id, p.side, p.px, p.qty, 0.0, RejectReason::PostOnly);
            return;
        }
        SimOrder o{p.id, p.side, p.px, p.qty, p.qty, 0.0, 0.0};
        o.queue_ahead = level_qty(o);  // join the back of the level
        orders_.push_back(o);
        report(p.t, ReportType::Ack, p.id, p.side, p.px, p.qty);
    }

    void arrive_cancel(const Pending& p) {
        for (std::size_t i = 0; i < orders_.size(); ++i) {
            if (orders_[i].id == p.id) {
                report(p.t, ReportType::Cancelled, p.id, orders_[i].side, orders_[i].px, orders_[i].remaining);
                orders_.erase(orders_.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
        report(p.t, ReportType::CancelReject, p.id, Side::Buy);  // already filled, or never arrived
    }

    void arrive_market(const Pending& p) {
        if (!rate_ok(p.t)) {
            ++n_rate_limited_;
            report(p.t, ReportType::Reject, p.id, p.side, 0.0, p.qty, 0.0, RejectReason::RateLimit);
            report(p.t, ReportType::MarketDone, p.id, p.side);
            return;
        }
        // Walk the opposite side level by level; one fill per level touched.
        const std::vector<Level> levels = p.side == Side::Buy ? book_.asks(1000) : book_.bids(1000);
        double left = p.qty;
        for (const Level& l : levels) {
            if (left <= 0.0) break;
            const double take = std::min(left, l.qty);
            SimOrder taker{p.id, p.side, 0.0, p.qty, take, 0.0, 0.0};
            fill(taker, p.t, take, l.price, kFillMarket, kTaker);
            left -= take;
        }
        if (left >= p.qty) report(p.t, ReportType::Reject, p.id, p.side, 0.0, p.qty, 0.0, RejectReason::NoLiquidity);
        report(p.t, ReportType::MarketDone, p.id, p.side);
    }

    // ref_mid: the market mid before the filling event (0: the current book's mid).
    void fill(SimOrder& o, double t, double qty, double px, int cause, int liquidity, double ref_mid = 0.0) {
        if (!(qty > 0.0)) return;
        const double fee = (liquidity == kMaker ? maker_fee_ : taker_fee_) * px * qty;
        account_.on_fill(o.side, px, qty, fee);
        o.remaining -= qty;
        ExecFill f;
        f.t_s = t;
        f.order_id = o.id;
        f.side = o.side;
        f.px_usdt = px;
        f.qty_btc = qty;
        f.fee_usdt = fee;
        f.mid_usdt = ref_mid > 0.0 ? ref_mid : (book_.valid() ? book_.mid() : px);
        f.limit_px_usdt = liquidity == kMaker ? o.px : 0.0;
        f.queue_ahead_btc = liquidity == kMaker ? o.queue_ahead : 0.0;
        f.liquidity = liquidity;
        f.cause = cause;
        f.regime = regime_;
        fills_.push_back(f);
        report(t, ReportType::Fill, o.id, o.side, px, qty, fee);
    }

    // Orders filled completely leave the book.
    void sweep_done() {
        orders_.erase(
            std::remove_if(orders_.begin(), orders_.end(), [](const SimOrder& o) { return o.remaining <= 1e-15; }),
            orders_.end());
    }

    SimConfig cfg_;
    double maker_fee_;
    double taker_fee_;
    OrderBook book_;
    Portfolio account_;
    std::vector<SimOrder> orders_;
    std::vector<double> before_;
    std::priority_queue<Pending, std::vector<Pending>, Later> pending_;
    std::deque<Report> reports_;
    std::deque<double> accepted_;
    std::vector<ExecFill> fills_;
    std::int64_t next_id_ = 1;
    std::uint64_t seq_ = 0;
    std::int64_t n_post_only_ = 0;
    std::int64_t n_rate_limited_ = 0;
    int regime_ = 0;
    double last_mid_ = 0.0;
};

// ---------------------------------------------------------------- backtest runner

enum EventKind : int { kEvBookLevel = 0, kEvBookClear = 1, kEvTrade = 2, kEvRegime = 3, kEvHealth = 4 };

// Columnar events, the C++ view of AresEvents (ares/capi.h).
struct EventColumns {
    std::int64_t n = 0;
    const std::int64_t* ts_ns = nullptr;
    const std::int32_t* kind = nullptr;
    const std::int32_t* side = nullptr;
    const double* px = nullptr;
    const double* qty = nullptr;
};

struct EquityPoint {
    double t_s = 0.0;        // seconds since the first event of the run
    std::int64_t ts_ns = 0;  // exchange time
    double equity_usdt = 0.0;
    double cash_usdt = 0.0;
    double inventory_btc = 0.0;
    double mid_usdt = 0.0;
};

struct SimSummary {
    double pnl_usdt = 0.0;
    double fees_usdt = 0.0;
    double max_drawdown = 0.0;
    double final_inventory_btc = 0.0;
    double final_cash_usdt = 0.0;
    double final_mid_usdt = 0.0;
    double volume_btc = 0.0;
    double max_abs_inventory_btc = 0.0;
    std::int64_t n_fills = 0;
    std::int64_t n_maker_fills = 0;
    std::int64_t n_taker_fills = 0;
    std::int64_t n_orders = 0;
    std::int64_t n_cancels = 0;
    std::int64_t n_post_only_rejects = 0;
    std::int64_t n_rate_limited = 0;
    std::int64_t n_decisions = 0;
    std::int64_t n_events = 0;
    bool killed = false;
};

class SimError : public std::runtime_error {
public:
    SimError(int status, const std::string& what) : std::runtime_error(what), status_(status) {}
    int status() const { return status_; }

private:
    int status_;
};

struct SimSinks {
    std::function<void(const ExecFill&)> fill;
    std::function<void(const EquityPoint&)> equity;
    // Every decision made, with the orders it sent (the live/backtest parity record).
    std::function<void(const StepRecord&, const std::vector<Action>&)> decision;
};

inline TraderOptions trader_options(const SimConfig& sc) {
    TraderOptions o;
    o.decision_interval_s = sc.decision_interval_s;
    o.flatten_on_kill = sc.flatten_on_kill;
    return o;
}

// The strategy's view of one exchange report, applied to the Trader (shared by the
// backtest runner and the live loop's replay gateway tests).
inline void apply_report(Trader& tr, const Report& r) {
    switch (r.type) {
        case ReportType::Ack:
            tr.on_ack(r.order_id);
            break;
        case ReportType::Reject:
            tr.on_reject(r.order_id);
            break;
        case ReportType::Fill:
            tr.on_fill(r.order_id, r.side, r.px_usdt, r.qty_btc, r.fee_usdt);
            break;
        case ReportType::Cancelled:
            tr.on_cancelled(r.order_id);
            break;
        case ReportType::CancelReject:
            tr.on_cancel_reject(r.order_id);
            break;
        case ReportType::MarketDone:
            tr.on_market_done();
            break;
    }
}

inline SimSummary run_backtest(const EventColumns& ev, const EngineConfig& cfg, const Params& params,
                               const SimConfig& sc, const SimSinks& sinks = {}) {
    if (ev.n < 0 || (ev.n > 0 && (!ev.ts_ns || !ev.kind || !ev.side || !ev.px || !ev.qty)))
        throw SimError(kErrNull, "events: NULL column");
    Trader tr(cfg, trader_options(sc));
    std::string why;
    if (const int st = tr.load_params(params, &why); st != kOk) throw SimError(st, why);
    if (ev.n > 0) tr.set_origin(ev.ts_ns[0]);

    ExchangeSim ex(sc, cfg.maker_fee_rate, cfg.taker_fee_rate, cfg.start_cash_usdt);

    SimSummary s;
    s.n_events = ev.n;
    // Times inside the simulator are seconds since the first event: an absolute epoch in
    // a double resolves only about 240 ns, relative times resolve picoseconds.
    const std::int64_t ts0 = ev.n > 0 ? ev.ts_ns[0] : 0;
    const auto rel = [ts0](std::int64_t ts) { return static_cast<double>(ts - ts0) * 1e-9; };
    const auto abs_ns = [ts0](double t) { return ts0 + static_cast<std::int64_t>(std::llround(t * 1e9)); };
    const int K = params.n_states;
    double pi[kMaxRegimes] = {1.0, 0.0, 0.0, 0.0};
    std::vector<DepthLevel> levels;
    std::vector<double> bp, bq, ap, aq;
    StepRecord rec;
    std::vector<Action> actions;
    double peak = cfg.start_cash_usdt;
    double next_sample = std::numeric_limits<double>::quiet_NaN();
    std::int64_t prev_ts = std::numeric_limits<std::int64_t>::min();

    const auto equity_now = [&]() { return ex.account().equity(ex.mid()); };
    const auto track = [&](double eq) {
        if (eq > peak) peak = eq;
        if (peak > 0.0) s.max_drawdown = std::max(s.max_drawdown, (peak - eq) / peak);
    };
    const auto drain_fills = [&]() {
        auto& fs = ex.new_fills();
        if (fs.empty()) return;
        for (ExecFill& f : fs) {
            f.ts_ns = abs_ns(f.t_s);
            ++s.n_fills;
            (f.liquidity == kMaker ? s.n_maker_fills : s.n_taker_fills)++;
            s.volume_btc += f.qty_btc;
            s.fees_usdt += f.fee_usdt;
            if (sinks.fill) sinks.fill(f);
        }
        fs.clear();
        s.max_abs_inventory_btc = std::max(s.max_abs_inventory_btc, std::fabs(ex.account().inventory()));
        if (ex.mid() > 0.0) track(equity_now());
    };
    const auto sample = [&](double t) {
        if (std::isnan(next_sample)) next_sample = t;
        while (next_sample <= t) {
            if (ex.mid() > 0.0) {
                const double eq = equity_now();
                track(eq);
                if (sinks.equity)
                    sinks.equity(EquityPoint{next_sample, abs_ns(next_sample), eq, ex.account().cash(),
                                             ex.account().inventory(), ex.mid()});
            }
            next_sample += sc.equity_sample_s;
        }
    };
    const auto on_report = [&](const Report& r) { apply_report(tr, r); };

    std::int64_t i = 0;
    while (i < ev.n) {
        const std::int64_t ts = ev.ts_ns[i];
        if (ts < prev_ts)
            throw SimError(kErrValidation, "events: timestamps must not decrease (row " + std::to_string(i) + ")");
        prev_ts = ts;
        const double t = rel(ts);
        sample(t);
        ex.advance(t);
        drain_fills();
        ex.deliver(t, on_report);

        bool decide_now = false;
        const int kind = ev.kind[i];
        if (kind == kEvBookLevel || kind == kEvBookClear) {
            bool replace = false;
            levels.clear();
            bp.clear();
            bq.clear();
            ap.clear();
            aq.clear();
            std::int64_t j = i;
            for (; j < ev.n && ev.ts_ns[j] == ts && (ev.kind[j] == kEvBookLevel || ev.kind[j] == kEvBookClear); ++j) {
                if (ev.kind[j] == kEvBookClear) {
                    replace = true;
                    continue;
                }
                const int side = ev.side[j];
                if (side != 0 && side != 1) throw SimError(kErrValidation, "events: book side must be 0 or 1");
                levels.push_back(DepthLevel{side, ev.px[j], ev.qty[j]});
                (side == 0 ? bp : ap).push_back(ev.px[j]);
                (side == 0 ? bq : aq).push_back(ev.qty[j]);
            }
            ex.on_depth(t, replace, levels);
            ex.refresh_mid();
            tr.on_depth(ts, replace, bp.data(), bq.data(), static_cast<int>(bp.size()), ap.data(), aq.data(),
                        static_cast<int>(ap.size()));
            decide_now = true;
            i = j;
        } else if (kind == kEvTrade) {
            const int agg = ev.side[i];
            if (agg != 1 && agg != -1) throw SimError(kErrValidation, "events: trade side must be +1 or -1");
            ex.on_trade(t, agg, ev.px[i], ev.qty[i]);
            tr.on_trade(ts, ev.px[i], ev.qty[i], agg);
            ++i;
        } else if (kind == kEvRegime) {
            double v[kMaxRegimes] = {0.0, 0.0, 0.0, 0.0};
            int n = 0;
            std::int64_t j = i;
            for (; j < ev.n && ev.ts_ns[j] == ts && ev.kind[j] == kEvRegime; ++j, ++n) {
                const int k = ev.side[j];
                if (k < 0 || k >= K || n >= K)
                    throw SimError(kErrValidation, "events: regime rows must index states 0.." + std::to_string(K - 1));
                v[k] = ev.px[j];
            }
            if (n != K) throw SimError(kErrValidation, "events: a regime vector needs " + std::to_string(K) + " rows");
            std::copy(v, v + K, pi);
            tr.set_regime(pi, K, normalized_entropy(pi, K));
            ex.set_regime_hint(static_cast<int>(std::max_element(pi, pi + K) - pi));
            decide_now = true;
            i = j;
        } else if (kind == kEvHealth) {
            const int health = ev.side[i];
            if (health < kHealthGreen || health > kHealthStop) throw SimError(kErrValidation, "events: bad health");
            tr.set_health(health);
            decide_now = true;
            ++i;
        } else {
            throw SimError(kErrValidation,
                           "events: unknown kind " + std::to_string(kind) + " at row " + std::to_string(i));
        }
        drain_fills();

        if (decide_now && tr.step(ts, rec, actions)) {
            ++s.n_decisions;
            if (rec.decision.reason == kReasonKilled) s.killed = true;
            s.n_rate_limited += rec.n_risk_rejected;
            for (const Action& a : actions) {
                if (a.type == kActCancel) {
                    ex.send_cancel(t, a.order_id);
                    ++s.n_cancels;
                } else if (a.type == kActPlace) {
                    ex.send_limit(t, a.order_id, a.side, a.px_usdt, a.qty_btc);
                    ++s.n_orders;
                } else {
                    ex.send_market(t, a.order_id, a.side, a.qty_btc);
                    ++s.n_orders;
                }
            }
            if (sinks.decision) sinks.decision(rec, actions);
        }
    }
    if (ev.n > 0) {
        const double t_end = rel(ev.ts_ns[ev.n - 1]);
        sample(t_end);
    }

    s.n_post_only_rejects = ex.post_only_rejects();
    s.n_rate_limited += ex.rate_limited();
    s.final_inventory_btc = ex.account().inventory();
    s.final_cash_usdt = ex.account().cash();
    s.final_mid_usdt = ex.mid();
    s.pnl_usdt = (ex.mid() > 0.0 ? ex.account().equity(ex.mid()) : ex.account().cash()) - cfg.start_cash_usdt;
    return s;
}

}  // namespace ares
