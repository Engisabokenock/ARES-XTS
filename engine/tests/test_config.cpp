// Contract 3: the parameter file. The C++ validator must accept the example and
// reject every fixture in docs/contracts/params_invalid/ (Python checks the same set).

#include <filesystem>
#include <string>

#include "ares/config.hpp"
#include "harness.hpp"

namespace fs = std::filesystem;

TEST(config_base_json_is_valid) {
    const auto c = ares::parse_config(ares::json::parse(ares_test::repo_file("config/base.json")));
    CHECK(c.symbol == "BTCUSDT");
    CHECK(c.tick_usdt > 0.0 && c.lot_btc > 0.0);
    CHECK(c.max_orders_per_min > 0);
    CHECK(c.require_validation);
}

TEST(params_example_is_valid) {
    const auto p = ares::parse_params(ares::json::parse(ares_test::repo_file("config/params/example.json")));
    CHECK(p.schema == 1);
    CHECK(p.symbol == "BTCUSDT");
    CHECK_NEAR(p.A[2][2], 0.95, 0);
    CHECK_NEAR(p.sigma_bps[2], 8.0, 0);
    CHECK_NEAR(p.fill_k[0], 1.5, 0);
    CHECK(!p.hawkes.has_value());
    const auto c = ares::parse_config(ares::json::parse(ares_test::repo_file("config/base.json")));
    CHECK(ares::validation_passes(p, c));
}

TEST(params_invalid_fixtures_are_all_rejected) {
    int n = 0;
    for (const auto& entry : fs::directory_iterator(fs::path(ARES_REPO_ROOT) / "docs/contracts/params_invalid")) {
        if (entry.path().extension() != ".json") continue;
        ++n;
        bool rejected = false;
        try {
            ares::parse_params(ares::json::parse(
                ares_test::repo_file("docs/contracts/params_invalid/" + entry.path().filename().string())));
        } catch (const ares::json::Error&) {
            rejected = true;
        } catch (const ares::ConfigError&) {
            rejected = true;
        }
        if (!rejected) std::printf("  accepted invalid fixture %s\n", entry.path().filename().string().c_str());
        CHECK(rejected);
    }
    CHECK(n >= 15);
}

TEST(params_failing_validation_parse_but_are_refused_live) {
    const auto c = ares::parse_config(ares::json::parse(ares_test::repo_file("config/base.json")));
    for (const char* name : {"dsr_low.json", "pbo_high.json"}) {
        const auto p = ares::parse_params(
            ares::json::parse(ares_test::repo_file(std::string("docs/contracts/params_live_refused/") + name)));
        std::string why;
        CHECK(!ares::validation_passes(p, c, &why));
        CHECK(!why.empty());
    }
}
