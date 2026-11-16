#pragma once
// Quote manager: turns the engine's decision (a target bid and ask) into the
// orders actually sent, given the orders already working (README sections 7, 12).
//
// Rules, in the order they apply:
//   staleness guard   book older than stale_s, or a cancel-all decision: cancel every
//                     working order and send nothing
//   tick rounding     bid rounded down, ask rounded up (never narrows the spread)
//   post-only         a bid is kept strictly below the best ask and an ask strictly
//                     above the best bid, so no order can take liquidity
//   fee floor         a two-sided quote must be wider than twice the maker fee
//   minimum size      the size is floored to the lot; below one lot or below the
//                     exchange's minimum notional the side is not quoted
//   exposure cap      inventory plus every open order on a side (orders whose cancel
//                     is still in flight included) never exceeds q_max, so no
//                     sequence of fills can breach the inventory cap
//   cancel/replace    a working order is kept while its price is within
//                     replace_tolerance_ticks of the target and it is not larger than
//                     the target; otherwise it is cancelled and a new one sent
//   one per side      at most one order per side that is not being cancelled; an
//                     order not yet acknowledged is never cancelled (the cancel could
//                     overtake it) and blocks a new order on its side until acked
// The kill switch's flattening market order is passed through, one at a time.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "ares/engine.hpp"
#include "ares/portfolio.hpp"

namespace ares {

struct QuoteManagerConfig {
    double tick_usdt = 0.0;
    double lot_btc = 0.0;
    double min_notional_usdt = 0.0;
    double maker_fee_rate = 0.0;
    double q_max_btc = 0.0;
    int replace_tolerance_ticks = 1;
    double stale_s = 0.0;
};

enum class OrderState { PendingNew, Live, PendingCancel };

struct WorkingOrder {
    std::int64_t id = 0;
    Side side = Side::Buy;
    double px = 0.0;
    double qty = 0.0;
    double remaining = 0.0;
    OrderState state = OrderState::PendingNew;
};

struct PlaceRequest {
    Side side = Side::Buy;
    double px = 0.0;
    double qty = 0.0;
};

enum QuotePlanFlag : int {
    kPlanStale = 1,          // book older than stale_s: everything cancelled
    kPlanCancelAll = 2,      // the decision asked for cancel-all
    kPlanPostOnlyClamp = 4,  // a price was moved back from the opposite touch
    kPlanFeeFloor = 8,       // two-sided quote narrower than twice the maker fee: not sent
    kPlanMinSize = 16,       // a side below one lot or the minimum notional
    kPlanExposureCap = 32,   // a size cut by open orders plus inventory against q_max
    kPlanKept = 64,          // a working order was within tolerance and kept
    kPlanAwaitingAck = 128,  // a side waits for an unacknowledged order
};

struct QuotePlan {
    std::vector<std::int64_t> cancels;
    std::vector<PlaceRequest> places;
    bool market = false;
    Side market_side = Side::Sell;
    double market_qty_btc = 0.0;
    int flags = 0;

    void clear() {
        cancels.clear();
        places.clear();
        market = false;
        market_qty_btc = 0.0;
        flags = 0;
    }
};

class QuoteManager {
public:
    explicit QuoteManager(QuoteManagerConfig cfg) : cfg_(cfg) {}

    const QuoteManagerConfig& config() const { return cfg_; }
    void set_config(const QuoteManagerConfig& cfg) { cfg_ = cfg; }

    // Plans cancels and new orders for one decision. q_btc is the inventory as known
    // from fill reports; book_ts_s the time of the last book event.
    void plan(const Decision& d, double now_s, double book_ts_s, double best_bid, double best_ask, double q_btc,
              QuotePlan& out) const {
        out.clear();
        if (d.market_side != 0 && d.market_qty_btc > 0.0 && market_in_flight_ == 0) {
            out.market = true;
            out.market_side = d.market_side > 0 ? Side::Buy : Side::Sell;
            out.market_qty_btc = d.market_qty_btc;
        }
        const bool stale = !(now_s - book_ts_s <= cfg_.stale_s);
        if (stale || d.cancel_all != 0) {
            out.flags |= stale ? kPlanStale : kPlanCancelAll;
            cancel_side(Side::Buy, out);
            cancel_side(Side::Sell, out);
            return;
        }

        Target bid = target(Side::Buy, d.bid_px_usdt, d.bid_qty_btc, best_bid, best_ask, out.flags);
        Target ask = target(Side::Sell, d.ask_px_usdt, d.ask_qty_btc, best_bid, best_ask, out.flags);
        if (bid.on && ask.on && !(ask.px - bid.px > 2.0 * cfg_.maker_fee_rate * 0.5 * (ask.px + bid.px))) {
            bid.on = ask.on = false;
            out.flags |= kPlanFeeFloor;
        }
        side_plan(Side::Buy, bid, q_btc, out);
        side_plan(Side::Sell, ask, q_btc, out);
    }

    // State changes, applied by the caller when it sends or hears back.
    void on_sent(std::int64_t id, const PlaceRequest& r) {
        orders_.push_back(WorkingOrder{id, r.side, r.px, r.qty, r.qty, OrderState::PendingNew});
    }
    void on_cancel_sent(std::int64_t id) {
        if (WorkingOrder* o = find(id)) o->state = OrderState::PendingCancel;
    }
    void on_ack(std::int64_t id) {
        if (WorkingOrder* o = find(id); o && o->state == OrderState::PendingNew) o->state = OrderState::Live;
    }
    void on_reject(std::int64_t id) { erase(id); }
    void on_fill(std::int64_t id, double qty_btc) {
        if (WorkingOrder* o = find(id)) {
            o->remaining -= qty_btc;
            if (o->remaining <= 0.5 * cfg_.lot_btc) erase(id);
        }
    }
    void on_cancelled(std::int64_t id) { erase(id); }
    // The order was already gone (filled) or unknown: its fills tell the rest.
    void on_cancel_reject(std::int64_t id) {
        if (WorkingOrder* o = find(id); o && o->state == OrderState::PendingCancel) o->state = OrderState::Live;
    }
    void on_market_sent() { ++market_in_flight_; }
    void on_market_done() { market_in_flight_ = std::max(0, market_in_flight_ - 1); }

    const std::vector<WorkingOrder>& orders() const { return orders_; }
    bool market_in_flight() const { return market_in_flight_ > 0; }

    // Remaining size of every open order on a side, orders being cancelled included.
    double open_qty(Side side) const {
        double s = 0.0;
        for (const auto& o : orders_)
            if (o.side == side) s += o.remaining;
        return s;
    }

private:
    struct Target {
        bool on = false;
        double px = 0.0;
        double qty = 0.0;
    };

    double floor_tick(double x) const { return std::floor(x / cfg_.tick_usdt + 1e-9) * cfg_.tick_usdt; }
    double ceil_tick(double x) const { return std::ceil(x / cfg_.tick_usdt - 1e-9) * cfg_.tick_usdt; }
    double floor_lot(double x) const { return std::floor(x / cfg_.lot_btc + 1e-9) * cfg_.lot_btc; }

    Target target(Side side, double px, double qty, double best_bid, double best_ask, int& flags) const {
        Target t;
        if (!(qty > 0.0) || !(px > 0.0)) return t;
        if (side == Side::Buy) {
            t.px = floor_tick(px);
            if (best_ask > 0.0 && t.px >= best_ask - 0.5 * cfg_.tick_usdt) {
                t.px = floor_tick(best_ask - cfg_.tick_usdt);
                flags |= kPlanPostOnlyClamp;
            }
        } else {
            t.px = ceil_tick(px);
            if (best_bid > 0.0 && t.px <= best_bid + 0.5 * cfg_.tick_usdt) {
                t.px = ceil_tick(best_bid + cfg_.tick_usdt);
                flags |= kPlanPostOnlyClamp;
            }
        }
        t.qty = floor_lot(qty);
        if (!(t.px > 0.0)) return t;
        if (t.qty < cfg_.lot_btc * (1.0 - 1e-9) || t.qty * t.px < cfg_.min_notional_usdt) {
            flags |= kPlanMinSize;
            return t;
        }
        t.on = true;
        return t;
    }

    void cancel_side(Side side, QuotePlan& out) const {
        for (const auto& o : orders_)
            if (o.side == side && o.state == OrderState::Live) out.cancels.push_back(o.id);
    }

    void side_plan(Side side, Target t, double q_btc, QuotePlan& out) const {
        const WorkingOrder* active = nullptr;  // the side's order that is not being cancelled
        for (const auto& o : orders_)
            if (o.side == side && o.state != OrderState::PendingCancel) active = &o;

        const double tol = cfg_.replace_tolerance_ticks * cfg_.tick_usdt;
        if (active != nullptr) {
            const bool keep = t.on && std::fabs(active->px - t.px) < tol - 1e-9 * cfg_.tick_usdt &&
                              active->remaining <= t.qty + 0.5 * cfg_.lot_btc;
            if (keep) {
                out.flags |= kPlanKept;
                return;
            }
            if (active->state == OrderState::PendingNew) {
                out.flags |= kPlanAwaitingAck;  // cancel it once acknowledged
                return;
            }
            out.cancels.push_back(active->id);
        }
        if (!t.on) return;

        // Every open order on this side may still fill, the one just cancelled included.
        const double open = open_qty(side);
        const double room = side == Side::Buy ? cfg_.q_max_btc - q_btc - open : cfg_.q_max_btc + q_btc - open;
        double qty = t.qty;
        if (room < qty) {
            qty = floor_lot(std::max(0.0, room));
            out.flags |= kPlanExposureCap;
        }
        if (qty < cfg_.lot_btc * (1.0 - 1e-9) || qty * t.px < cfg_.min_notional_usdt) return;
        out.places.push_back(PlaceRequest{side, t.px, qty});
    }

    WorkingOrder* find(std::int64_t id) {
        for (auto& o : orders_)
            if (o.id == id) return &o;
        return nullptr;
    }
    void erase(std::int64_t id) {
        orders_.erase(
            std::remove_if(orders_.begin(), orders_.end(), [id](const WorkingOrder& o) { return o.id == id; }),
            orders_.end());
    }

    QuoteManagerConfig cfg_;
    std::vector<WorkingOrder> orders_;
    int market_in_flight_ = 0;
};

}  // namespace ares
