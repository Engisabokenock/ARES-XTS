#include "ares/portfolio.hpp"
#include "harness.hpp"

TEST(portfolio_average_cost_and_fees) {
    ares::Portfolio p(1000.0);
    p.on_fill(ares::Side::Buy, 100.0, 2.0, 0.2);
    p.on_fill(ares::Side::Buy, 110.0, 2.0, 0.0);
    CHECK_NEAR(p.inventory(), 4.0, 1e-12);
    CHECK_NEAR(p.avg_entry(), 105.0, 1e-12);
    p.on_fill(ares::Side::Sell, 120.0, 3.0, 0.0);
    CHECK_NEAR(p.realized_pnl(), 3.0 * 15.0, 1e-9);
    CHECK_NEAR(p.inventory(), 1.0, 1e-12);
    // Flip to short: the remainder opens at the fill price.
    p.on_fill(ares::Side::Sell, 90.0, 3.0, 0.0);
    CHECK_NEAR(p.inventory(), -2.0, 1e-12);
    CHECK_NEAR(p.avg_entry(), 90.0, 1e-12);
    CHECK_NEAR(p.fees(), 0.2, 1e-12);
    // Equity identity: start + realised + unrealised - fees.
    const double mark = 95.0;
    CHECK_NEAR(p.pnl(mark), p.realized_pnl() + p.unrealized_pnl(mark) - p.fees(), 1e-9);
}
