#pragma once
// Engine configuration (config/base.json, schema config/schema.json): numbers
// that matter but are not fitted. The fitted parameter file is ares/params.hpp.
// The checks mirror the JSON Schema rule for rule; Python validates the same file
// (strategy/ares/core/config.py). The cfg_detail helpers are shared with params.hpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "ares/features.hpp"
#include "ares/json.hpp"
#include "ares/unwind.hpp"

namespace ares {

class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

constexpr int kConfigSchema = 1;

struct EngineConfig {
    std::string symbol;
    double tick_usdt = 0.0;
    double lot_btc = 0.0;
    double maker_fee_rate = 0.0;
    double taker_fee_rate = 0.0;
    double min_notional_usdt = 0.0;
    double start_cash_usdt = 0.0;
    double quote_size_btc = 0.0;
    double entropy_shrink = 0.0;
    int replace_tolerance_ticks = 1;
    FeatureConfig features;
    int max_orders_per_min = 0;
    double stale_s = 0.0;
    double regime_fallback_s = 0.0;
    double amber_spread_mult = 0.0;
    double amber_size_mult = 0.0;
    UnwindConfig unwind;
    bool require_validation = true;
    double dsr_min = 0.0;
    double pbo_max = 0.0;
};

namespace cfg_detail {

inline std::string join(const std::string& path, const char* key) { return path.empty() ? key : path + "." + key; }

inline const json::Value& req(const json::Value& o, const std::string& path, const char* key) {
    if (!o.is_object()) throw ConfigError(path + ": must be an object");
    const json::Value* v = o.find(key);
    if (!v) throw ConfigError(join(path, key) + ": missing");
    return *v;
}

inline const json::Value& obj(const json::Value& o, const std::string& path, const char* key) {
    const json::Value& v = req(o, path, key);
    if (!v.is_object()) throw ConfigError(join(path, key) + ": must be an object");
    return v;
}

// Pointer forms for binding at call sites: the result points into the document,
// not into the temporary path string (avoids GCC's -Wdangling-reference heuristic).
inline const json::Value* section(const json::Value& o, const std::string& path, const char* key) {
    return &obj(o, path, key);
}
inline const json::Value* field(const json::Value& o, const std::string& path, const char* key) {
    return &req(o, path, key);
}

// Range check: lo/hi bound the value, *_open makes the bound exclusive.
inline double check_range(double x, const std::string& where, double lo, double hi, bool lo_open, bool hi_open) {
    if (!std::isfinite(x)) throw ConfigError(where + ": must be a finite number");
    if (lo_open ? !(x > lo) : !(x >= lo)) throw ConfigError(where + ": below its minimum");
    if (hi_open ? !(x < hi) : !(x <= hi)) throw ConfigError(where + ": above its maximum");
    return x;
}

inline double num(const json::Value& o, const std::string& path, const char* key, double lo, double hi,
                  bool lo_open = false, bool hi_open = false) {
    const json::Value& v = req(o, path, key);
    if (!v.is_number()) throw ConfigError(join(path, key) + ": must be a number");
    return check_range(v.as_number(), join(path, key), lo, hi, lo_open, hi_open);
}

inline int integer(const json::Value& o, const std::string& path, const char* key, int lo, int hi) {
    const double x = num(o, path, key, lo, hi);
    if (std::floor(x) != x) throw ConfigError(join(path, key) + ": must be an integer");
    return static_cast<int>(x);
}

template <std::size_t N>
std::array<double, N> nums(const json::Value& o, const std::string& path, const char* key, double lo, double hi,
                           bool lo_open = false) {
    const json::Value& v = req(o, path, key);
    if (!v.is_array() || v.as_array().size() != N)
        throw ConfigError(join(path, key) + ": must be an array of " + std::to_string(N) + " numbers");
    std::array<double, N> out{};
    for (std::size_t i = 0; i < N; ++i) {
        const json::Value& e = v.as_array()[i];
        const std::string where = join(path, key) + "[" + std::to_string(i) + "]";
        if (!e.is_number()) throw ConfigError(where + ": must be a number");
        out[i] = check_range(e.as_number(), where, lo, hi, lo_open, false);
    }
    return out;
}

inline std::string str(const json::Value& o, const std::string& path, const char* key) {
    const json::Value& v = req(o, path, key);
    if (!v.is_string() || v.as_string().empty()) throw ConfigError(join(path, key) + ": must be a non-empty string");
    return v.as_string();
}

inline bool boolean(const json::Value& o, const std::string& path, const char* key) {
    const json::Value& v = req(o, path, key);
    if (!v.is_bool()) throw ConfigError(join(path, key) + ": must be true or false");
    return v.as_bool();
}

constexpr double kInf = 1e300;

}  // namespace cfg_detail

inline EngineConfig parse_config(const json::Value& root) {
    using namespace cfg_detail;
    EngineConfig c;
    if (integer(root, "", "schema", 0, 1000) != kConfigSchema) throw ConfigError("schema: unsupported version");
    c.symbol = str(root, "", "symbol");
    const auto& ex = *section(root, "", "exchange");
    c.tick_usdt = num(ex, "exchange", "tick_usdt", 0, kInf, true);
    c.lot_btc = num(ex, "exchange", "lot_btc", 0, kInf, true);
    c.maker_fee_rate = num(ex, "exchange", "maker_fee_rate", -0.01, 0.01);
    c.taker_fee_rate = num(ex, "exchange", "taker_fee_rate", 0, 0.01);
    c.min_notional_usdt = num(ex, "exchange", "min_notional_usdt", 0, kInf);
    c.start_cash_usdt = num(obj(root, "", "account"), "account", "start_cash_usdt", 0, kInf, true);
    const auto& q = *section(root, "", "quoting");
    c.quote_size_btc = num(q, "quoting", "quote_size_btc", 0, kInf, true);
    c.entropy_shrink = num(q, "quoting", "entropy_shrink", 0, 1);
    c.replace_tolerance_ticks = integer(q, "quoting", "replace_tolerance_ticks", 1, 1000);
    const auto& f = *section(root, "", "features");
    c.features.levels = static_cast<std::size_t>(integer(f, "features", "levels", 1, 1000));
    c.features.ofi_level_decay = num(f, "features", "ofi_level_decay", 0, 1, true);
    c.features.ofi_norm_halflife_s = num(f, "features", "ofi_norm_halflife_s", 0, kInf, true);
    c.features.vol_halflife_s = num(f, "features", "vol_halflife_s", 0, kInf, true);
    c.features.imbalance_levels = static_cast<std::size_t>(integer(f, "features", "imbalance_levels", 1, 1000));
    const auto& r = *section(root, "", "risk");
    c.max_orders_per_min = integer(r, "risk", "max_orders_per_min", 1, 100000);
    c.stale_s = num(r, "risk", "stale_s", 0, kInf, true);
    c.regime_fallback_s = num(r, "risk", "regime_fallback_s", 0, kInf, true);
    const auto& h = *section(root, "", "health");
    c.amber_spread_mult = num(h, "health", "amber_spread_mult", 1, kInf);
    c.amber_size_mult = num(h, "health", "amber_size_mult", 0, 1);
    const auto& u = *section(root, "", "unwind");
    c.unwind.horizon_s = num(u, "unwind", "horizon_s", 0, 3600);
    c.unwind.risk_aversion_per_usdt = num(u, "unwind", "risk_aversion_per_usdt", 0, kInf);
    c.unwind.impact_eta = num(u, "unwind", "impact_eta", 0, kInf, true);
    c.unwind.max_touch_participation = num(u, "unwind", "max_touch_participation", 0, 1, true);
    c.unwind.depth_levels = integer(u, "unwind", "depth_levels", 1, 1000);
    const auto& l = *section(root, "", "live");
    c.require_validation = boolean(l, "live", "require_validation");
    c.dsr_min = num(l, "live", "dsr_min", 0, 1);
    c.pbo_max = num(l, "live", "pbo_max", 0, 1);
    return c;
}

}  // namespace ares
