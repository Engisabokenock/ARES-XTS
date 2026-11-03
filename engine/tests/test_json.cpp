#include <string>

#include "ares/json.hpp"
#include "harness.hpp"

namespace {

bool rejects(const std::string& text) {
    try {
        ares::json::parse(text);
        return false;
    } catch (const ares::json::Error&) {
        return true;
    }
}

}  // namespace

TEST(json_parses_values) {
    const auto v =
        ares::json::parse(R"({"a": 1.5e2, "b": [true, false, null], "c": "x\"y\u00e9\ud83d\ude00", "d": {}})");
    CHECK(v.is_object());
    CHECK_NEAR(v.find("a")->as_number(), 150.0, 0);
    CHECK(v.find("b")->as_array().size() == 3);
    CHECK(v.find("b")->as_array()[0].as_bool());
    CHECK(v.find("b")->as_array()[2].is_null());
    CHECK(v.find("c")->as_string() == "x\"y\xC3\xA9\xF0\x9F\x98\x80");
    CHECK(v.find("d")->is_object());
    CHECK(v.find("missing") == nullptr);
    CHECK_NEAR(ares::json::parse("-0.000125").as_number(), -0.000125, 0);
}

TEST(json_rejects_malformed_input) {
    CHECK(rejects(""));
    CHECK(rejects("{"));
    CHECK(rejects("{\"a\": 1,}"));
    CHECK(rejects("[1 2]"));
    CHECK(rejects("01"));
    CHECK(rejects("1."));
    CHECK(rejects("NaN"));
    CHECK(rejects("{\"a\": 1, \"a\": 2}"));  // duplicate keys are ambiguous
    CHECK(rejects("\"\\ud800\""));           // unpaired surrogate
    CHECK(rejects("\"tab\there\""));         // raw control character
    CHECK(rejects("{} x"));
    std::string deep(100, '[');
    deep += std::string(100, ']');
    CHECK(rejects(deep));  // nesting limit
}

TEST(json_type_errors_throw) {
    const auto v = ares::json::parse("{\"a\": \"1\"}");
    bool threw = false;
    try {
        (void)v.find("a")->as_number();
    } catch (const ares::json::Error&) {
        threw = true;
    }
    CHECK(threw);
}
