// The operational configuration (config/base.json). The parameter file is test_params.cpp.

#include <string>

#include "ares/config.hpp"
#include "harness.hpp"

TEST(config_base_json_is_valid) {
    const auto c = ares::parse_config(ares::json::parse(ares_test::repo_file("config/base.json")));
    CHECK(c.symbol == "BTCUSDT");
    CHECK(c.tick_usdt > 0.0 && c.lot_btc > 0.0);
    CHECK(c.max_orders_per_min > 0);
    CHECK(c.require_validation);
    CHECK(c.min_notional_usdt > 0.0 && c.replace_tolerance_ticks >= 1);
}

TEST(config_rejects_out_of_range_values) {
    std::string bad = ares_test::repo_file("config/base.json");
    const std::string key = "\"replace_tolerance_ticks\": 1";
    bad.replace(bad.find(key), key.size(), "\"replace_tolerance_ticks\": 0");
    bool threw = false;
    try {
        ares::parse_config(ares::json::parse(bad));
    } catch (const ares::ConfigError&) {
        threw = true;
    }
    CHECK(threw);
}
