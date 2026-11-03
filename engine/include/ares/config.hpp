#pragma once
// Engine configuration (config/base.json) and the fitted parameter file
// (config/params/*.json, contract: config/params/schema.json).
//
// The checks here mirror the JSON Schema rule for rule, plus the row-sum rule
// on the transition matrix that JSON Schema cannot express. Python validates
// the same files (strategy/ares/core/params.py); both reject every fixture in
// docs/contracts/params_invalid/.

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "ares/features.hpp"
#include "ares/json.hpp"
#include "ares/quoting.hpp"

namespace ares {

class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

constexpr int kParamsSchema = 1;
constexpr int kConfigSchema = 1;

struct EngineConfig {
    std::string symbol;
    double tick_usdt = 0.0;
    double lot_btc = 0.0;
    double maker_fee_rate = 0.0;
    double taker_fee_rate = 0.0;
    double start_cash_usdt = 0.0;
    double quote_size_btc = 0.0;
    double entropy_shrink = 0.0;
    FeatureConfig features;
    int max_orders_per_min = 0;
    double stale_s = 0.0;
    double regime_fallback_s = 0.0;
    double amber_spread_mult = 0.0;
    double amber_size_mult = 0.0;
    bool require_validation = true;
    double dsr_min = 0.0;
    double pbo_max = 0.0;
};

struct HawkesParams {
    std::array<double, 4> mu{};
    std::array<std::array<double, 4>, 4> alpha{};
    std::array<double, 4> beta{};
};

struct Params {
    int schema = 0;
    std::string version;
    std::string symbol;
    double dt_s = 0.0;
    std::array<std::array<double, kRegimes>, kRegimes> A{};
    std::array<double, kRegimes> mu{}, sigma_bps{}, lam{}, mu_j{}, sigma_j{};
    std::array<double, kRegimes> fill_k{}, fill_A{};
    double gamma_per_usdt = 0.0;
    double tau_s = 0.0;
    double pull_liquidation = 0.0;
    double entropy_widen = 0.0;
    double q_max_btc = 0.0;
    double max_notional_usdt = 0.0;
    double daily_loss_usdt = 0.0;
    double max_drawdown = 0.0;
    std::string validation_report;
    double dsr = 0.0;
    double pbo = 0.0;
    std::optional<HawkesParams> hawkes;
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
    c.start_cash_usdt = num(obj(root, "", "account"), "account", "start_cash_usdt", 0, kInf, true);
    const auto& q = *section(root, "", "quoting");
    c.quote_size_btc = num(q, "quoting", "quote_size_btc", 0, kInf, true);
    c.entropy_shrink = num(q, "quoting", "entropy_shrink", 0, 1);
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
    const auto& l = *section(root, "", "live");
    c.require_validation = boolean(l, "live", "require_validation");
    c.dsr_min = num(l, "live", "dsr_min", 0, 1);
    c.pbo_max = num(l, "live", "pbo_max", 0, 1);
    return c;
}

inline Params parse_params(const json::Value& root) {
    using namespace cfg_detail;
    Params p;
    p.schema = integer(root, "", "schema", 0, 1000);
    if (p.schema != kParamsSchema) throw ConfigError("schema: unsupported version");
    p.version = str(root, "", "version");
    p.symbol = str(root, "", "symbol");
    const auto& fitted = *section(root, "", "fitted_on");
    for (const char* key : {"from", "to"}) {
        const std::string d = str(fitted, "fitted_on", key);
        const bool ok = d.size() == 10 && d[4] == '-' && d[7] == '-' &&
                        std::all_of(d.begin(), d.end(), [](char ch) { return ch == '-' || (ch >= '0' && ch <= '9'); });
        if (!ok) throw ConfigError(join("fitted_on", key) + ": must be a YYYY-MM-DD date");
    }

    const auto& hmm = *section(root, "", "hmm");
    p.dt_s = num(hmm, "hmm", "dt_s", 0, kInf, true);
    const json::Value& A = *field(hmm, "hmm", "A");
    if (!A.is_array() || A.as_array().size() != kRegimes) throw ConfigError("hmm.A: must be a 3x3 array");
    for (int i = 0; i < kRegimes; ++i) {
        const json::Value& row = A.as_array()[static_cast<std::size_t>(i)];
        if (!row.is_array() || row.as_array().size() != kRegimes) throw ConfigError("hmm.A: must be a 3x3 array");
        double sum = 0.0;
        for (int j = 0; j < kRegimes; ++j) {
            const json::Value& e = row.as_array()[static_cast<std::size_t>(j)];
            const std::string where = "hmm.A[" + std::to_string(i) + "][" + std::to_string(j) + "]";
            if (!e.is_number()) throw ConfigError(where + ": must be a number");
            p.A[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                check_range(e.as_number(), where, 0, 1, false, false);
            sum += e.as_number();
        }
        if (std::fabs(sum - 1.0) > 1e-6) throw ConfigError("hmm.A[" + std::to_string(i) + "]: row must sum to 1");
    }
    p.mu = nums<kRegimes>(hmm, "hmm", "mu", -kInf, kInf);
    p.sigma_bps = nums<kRegimes>(hmm, "hmm", "sigma", 0, kInf, true);
    p.lam = nums<kRegimes>(hmm, "hmm", "lam", 0, kInf);
    p.mu_j = nums<kRegimes>(hmm, "hmm", "muJ", -kInf, kInf);
    p.sigma_j = nums<kRegimes>(hmm, "hmm", "sigJ", 0, kInf, true);

    const auto& fills = *section(root, "", "fills");
    p.fill_k = nums<kRegimes>(fills, "fills", "k", 0, kInf, true);
    p.fill_A = nums<kRegimes>(fills, "fills", "A", 0, kInf, true);

    const auto& q = *section(root, "", "quoting");
    p.gamma_per_usdt = num(q, "quoting", "gamma", 0, kInf, true);
    p.tau_s = num(q, "quoting", "tau_s", 0, kInf, true);
    p.pull_liquidation = num(q, "quoting", "pull_liquidation", 0, 1, true);
    p.entropy_widen = num(q, "quoting", "entropy_widen", 0, kInf);

    const auto& r = *section(root, "", "risk");
    p.q_max_btc = num(r, "risk", "q_max", 0, kInf, true);
    p.max_notional_usdt = num(r, "risk", "max_notional", 0, kInf, true);
    p.daily_loss_usdt = num(r, "risk", "daily_loss", 0, kInf, true);
    p.max_drawdown = num(r, "risk", "max_drawdown", 0, 1, true, true);

    const auto& v = *section(root, "", "validation");
    p.validation_report = str(v, "validation", "report");
    p.dsr = num(v, "validation", "dsr", 0, 1);
    p.pbo = num(v, "validation", "pbo", 0, 1);

    if (const json::Value* hk = root.find("hawkes")) {
        if (!hk->is_object()) throw ConfigError("hawkes: must be an object");
        HawkesParams hp;
        hp.mu = nums<4>(*hk, "hawkes", "mu", 0, kInf, true);
        hp.beta = nums<4>(*hk, "hawkes", "beta", 0, kInf, true);
        const json::Value& al = *field(*hk, "hawkes", "alpha");
        if (!al.is_array() || al.as_array().size() != 4) throw ConfigError("hawkes.alpha: must be a 4x4 array");
        for (std::size_t i = 0; i < 4; ++i) {
            const json::Value& row = al.as_array()[i];
            if (!row.is_array() || row.as_array().size() != 4) throw ConfigError("hawkes.alpha: must be a 4x4 array");
            for (std::size_t j = 0; j < 4; ++j) {
                const json::Value& e = row.as_array()[j];
                if (!e.is_number()) throw ConfigError("hawkes.alpha: must hold numbers");
                hp.alpha[i][j] = check_range(e.as_number(), "hawkes.alpha", 0, kInf, false, false);
            }
        }
        p.hawkes = hp;
    }
    return p;
}

// The live loop refuses a parameter file whose validation block does not pass.
inline bool validation_passes(const Params& p, const EngineConfig& c, std::string* why = nullptr) {
    if (p.dsr < c.dsr_min) {
        if (why) *why = "validation.dsr below live.dsr_min";
        return false;
    }
    if (p.pbo > c.pbo_max) {
        if (why) *why = "validation.pbo above live.pbo_max";
        return false;
    }
    return true;
}

}  // namespace ares
