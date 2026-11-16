// Contract 3: the parameter file (schema 2). The C++ validator must accept the
// example and every file in docs/contracts/params_valid/, and reject every
// fixture in docs/contracts/params_invalid/; Python checks the same sets.

#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>

#include "ares/params.hpp"
#include "harness.hpp"

namespace fs = std::filesystem;

namespace {

// Number of .json files in dir that the validator rejects; total receives the file count.
int count_rejected(const std::string& dir, int& total) {
    int rejected = 0;
    total = 0;
    for (const auto& entry : fs::directory_iterator(fs::path(ARES_REPO_ROOT) / dir)) {
        if (entry.path().extension() != ".json") continue;
        ++total;
        bool r = false;
        try {
            ares::parse_params_text(ares_test::repo_file(dir + "/" + entry.path().filename().string()));
        } catch (const ares::json::Error&) {
            r = true;
        } catch (const ares::ConfigError&) {
            r = true;
        }
        if (r) ++rejected;
        const bool expect_reject = dir.find("invalid") != std::string::npos;
        if (r != expect_reject)
            std::printf("  %s fixture %s\n", r ? "rejected valid" : "accepted invalid",
                        entry.path().filename().string().c_str());
    }
    return rejected;
}

}  // namespace

TEST(params_example_is_valid) {
    const auto p = ares::parse_params_text(ares_test::repo_file("config/params/example.json"));
    CHECK(p.schema == 2);
    CHECK(p.symbol == "BTCUSDT");
    CHECK(p.n_states == 3 && p.liquidation_state() == 2);
    CHECK_NEAR(p.A[2][2], 0.95, 0);
    CHECK_NEAR(p.sigma_bps[2], 8.0, 0);
    CHECK_NEAR(p.fill_k[0], 1.5, 0);
    CHECK_NEAR(p.pi0[0], 0.6, 0);
    CHECK(p.labels.size() == 3 && p.labels[2] == "liquidation");
    CHECK(p.jump_model == "poisson");
    CHECK(p.fitted_from == "2026-11-09" && p.fitted_to == "2026-12-02");
    CHECK(!p.hawkes.has_value());
    const auto c = ares::parse_config(ares::json::parse(ares_test::repo_file("config/base.json")));
    CHECK(ares::validation_passes(p, c));
}

TEST(params_two_and_four_states_are_valid) {
    const auto two = ares::parse_params_text(ares_test::repo_file("docs/contracts/params_valid/two_states.json"));
    CHECK(two.n_states == 2 && two.liquidation_state() == 1);
    CHECK_NEAR(two.A[0][0] + two.A[0][1], 1.0, 1e-12);
    const auto four = ares::parse_params_text(ares_test::repo_file("docs/contracts/params_valid/four_states.json"));
    CHECK(four.n_states == 4 && four.liquidation_state() == 3);
    CHECK(four.sigma_bps[3] > four.sigma_bps[2]);
    int total = 0;
    CHECK(count_rejected("docs/contracts/params_valid", total) == 0);
    CHECK(total >= 2);
}

TEST(params_without_optional_fields_get_defaults) {
    std::string doc = ares_test::repo_file("config/params/example.json");
    // Drop pi0, jump_model and labels: pi0 becomes uniform, labels empty, jumps Poisson.
    // (labels is replaced by a key the engine does not know, which it ignores.)
    const std::pair<std::string, std::string> edits[] = {
        {"\"pi0\": [0.6, 0.3, 0.1],", ""},
        {"\"jump_model\": \"poisson\",", ""},
        {"\"labels\": [\"calm\", \"volatile\", \"liquidation\"]", "\"note\": \"unlabelled\""}};
    for (const auto& [cut, with] : edits) {
        const auto at = doc.find(cut);
        CHECK(at != std::string::npos);
        if (at != std::string::npos) doc.replace(at, cut.size(), with);
    }
    const auto p = ares::parse_params_text(doc);
    CHECK_NEAR(p.pi0[0], 1.0 / 3.0, 0);
    CHECK_NEAR(p.pi0[2], 1.0 / 3.0, 0);
    CHECK(p.labels.empty());
    CHECK(p.jump_model == "poisson");
}

TEST(params_invalid_fixtures_are_all_rejected) {
    int total = 0;
    const int rejected = count_rejected("docs/contracts/params_invalid", total);
    CHECK(rejected == total);
    CHECK(total >= 24);
}

TEST(params_failing_validation_parse_but_are_refused_live) {
    const auto c = ares::parse_config(ares::json::parse(ares_test::repo_file("config/base.json")));
    for (const char* name : {"dsr_low.json", "pbo_high.json"}) {
        const auto p =
            ares::parse_params_text(ares_test::repo_file(std::string("docs/contracts/params_live_refused/") + name));
        std::string why;
        CHECK(!ares::validation_passes(p, c, &why));
        CHECK(!why.empty());
    }
}
