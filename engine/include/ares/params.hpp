#pragma once
// The fitted parameter file (config/params/<date>_v<N>.json, contract 3,
// schema config/params/schema.json, version 2).
//
// The checks mirror the JSON Schema rule for rule, plus the rules it cannot
// express: every per-state array has the same length K (2 to 4 states) and
// hmm.A is K x K; each row of hmm.A (and hmm.pi0, when present) sums to 1;
// hmm.sigma is sorted ascending, so state K-1 is the most violent regime (the
// one the liquidation pull applies to). Python validates the same files
// (strategy/ares/core/params.py); both reject every fixture in
// docs/contracts/params_invalid/ and accept every one in params_valid/.

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "ares/config.hpp"
#include "ares/json.hpp"
#include "ares/quoting.hpp"

namespace ares {

constexpr int kParamsSchema = 2;
constexpr int kMinRegimes = 2;
constexpr double kRowSumTol = 1e-6;

struct HawkesParams {
    std::array<double, 4> mu{};
    std::array<std::array<double, 4>, 4> alpha{};
    std::array<double, 4> beta{};
};

using RegimeArray = std::array<double, kMaxRegimes>;

struct Params {
    int schema = 0;
    std::string version;
    std::string symbol;
    std::string fitted_from, fitted_to;
    int n_states = 0;  // K: entries [0, K) of every per-state array are meaningful
    double dt_s = 0.0;
    std::array<RegimeArray, kMaxRegimes> A{};
    RegimeArray mu{}, sigma_bps{}, lam{}, mu_j{}, sigma_j{};
    RegimeArray pi0{};  // uniform when the file has none
    std::string jump_model = "poisson";
    std::vector<std::string> labels;
    RegimeArray fill_k{}, fill_A{};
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

    int liquidation_state() const { return n_states - 1; }
};

namespace params_detail {

using cfg_detail::check_range;
using cfg_detail::join;

// A per-state array of exactly k numbers (k = 0: any length from kMinRegimes to
// kMaxRegimes, reported through k).
inline RegimeArray state_array(const json::Value& o, const std::string& path, const char* key, int& k, double lo,
                               double hi, bool lo_open) {
    const json::Value& v = cfg_detail::req(o, path, key);
    const std::string where = join(path, key);
    if (!v.is_array()) throw ConfigError(where + ": must be an array");
    const auto n = static_cast<int>(v.as_array().size());
    if (n < kMinRegimes || n > kMaxRegimes)
        throw ConfigError(where + ": must hold " + std::to_string(kMinRegimes) + " to " + std::to_string(kMaxRegimes) +
                          " states");
    if (k == 0) k = n;
    if (n != k) throw ConfigError(where + ": has " + std::to_string(n) + " states, expected " + std::to_string(k));
    RegimeArray out{};
    for (int i = 0; i < n; ++i) {
        const json::Value& e = v.as_array()[static_cast<std::size_t>(i)];
        const std::string at = where + "[" + std::to_string(i) + "]";
        if (!e.is_number()) throw ConfigError(at + ": must be a number");
        out[static_cast<std::size_t>(i)] = check_range(e.as_number(), at, lo, hi, lo_open, false);
    }
    return out;
}

inline void check_date(const std::string& d, const std::string& where) {
    bool ok = d.size() == 10 && d[4] == '-' && d[7] == '-';
    for (std::size_t i = 0; ok && i < d.size(); ++i) ok = (i == 4 || i == 7) ? true : (d[i] >= '0' && d[i] <= '9');
    if (!ok) throw ConfigError(where + ": must be a YYYY-MM-DD date");
}

inline void check_sum(const RegimeArray& row, int k, const std::string& where) {
    double s = 0.0;
    for (int j = 0; j < k; ++j) s += row[static_cast<std::size_t>(j)];
    if (std::fabs(s - 1.0) > kRowSumTol) throw ConfigError(where + ": must sum to 1");
}

}  // namespace params_detail

inline Params parse_params(const json::Value& root) {
    using namespace cfg_detail;
    using namespace params_detail;
    Params p;
    p.schema = integer(root, "", "schema", 0, 1000);
    if (p.schema != kParamsSchema) throw ConfigError("schema: unsupported version " + std::to_string(p.schema));
    p.version = str(root, "", "version");
    p.symbol = str(root, "", "symbol");
    const auto& fitted = *section(root, "", "fitted_on");
    p.fitted_from = str(fitted, "fitted_on", "from");
    p.fitted_to = str(fitted, "fitted_on", "to");
    check_date(p.fitted_from, "fitted_on.from");
    check_date(p.fitted_to, "fitted_on.to");

    const auto& hmm = *section(root, "", "hmm");
    p.dt_s = num(hmm, "hmm", "dt_s", 0, kInf, true);
    int k = 0;
    p.sigma_bps = state_array(hmm, "hmm", "sigma", k, 0, kInf, true);
    p.n_states = k;
    for (int i = 1; i < k; ++i)
        if (p.sigma_bps[static_cast<std::size_t>(i)] < p.sigma_bps[static_cast<std::size_t>(i - 1)])
            throw ConfigError("hmm.sigma: states must be sorted by volatility, calmest first");
    p.mu = state_array(hmm, "hmm", "mu", k, -kInf, kInf, false);
    p.lam = state_array(hmm, "hmm", "lam", k, 0, kInf, false);
    p.mu_j = state_array(hmm, "hmm", "muJ", k, -kInf, kInf, false);
    p.sigma_j = state_array(hmm, "hmm", "sigJ", k, 0, kInf, true);

    const json::Value& A = *field(hmm, "hmm", "A");
    if (!A.is_array() || static_cast<int>(A.as_array().size()) != k)
        throw ConfigError("hmm.A: must be a " + std::to_string(k) + "x" + std::to_string(k) + " array");
    for (int i = 0; i < k; ++i) {
        const json::Value& row = A.as_array()[static_cast<std::size_t>(i)];
        if (!row.is_array() || static_cast<int>(row.as_array().size()) != k)
            throw ConfigError("hmm.A: must be a " + std::to_string(k) + "x" + std::to_string(k) + " array");
        auto& out = p.A[static_cast<std::size_t>(i)];
        for (int j = 0; j < k; ++j) {
            const json::Value& e = row.as_array()[static_cast<std::size_t>(j)];
            const std::string where = "hmm.A[" + std::to_string(i) + "][" + std::to_string(j) + "]";
            if (!e.is_number()) throw ConfigError(where + ": must be a number");
            out[static_cast<std::size_t>(j)] = check_range(e.as_number(), where, 0, 1, false, false);
        }
        check_sum(out, k, "hmm.A[" + std::to_string(i) + "]");
    }
    if (hmm.find("pi0") != nullptr) {
        p.pi0 = state_array(hmm, "hmm", "pi0", k, 0, 1, false);
        check_sum(p.pi0, k, "hmm.pi0");
    } else {
        for (int i = 0; i < k; ++i) p.pi0[static_cast<std::size_t>(i)] = 1.0 / k;
    }
    if (const json::Value* jm = hmm.find("jump_model")) {
        if (!jm->is_string() || (jm->as_string() != "poisson" && jm->as_string() != "first_order"))
            throw ConfigError("hmm.jump_model: must be \"poisson\" or \"first_order\"");
        p.jump_model = jm->as_string();
    }
    if (const json::Value* lb = hmm.find("labels")) {
        if (!lb->is_array() || static_cast<int>(lb->as_array().size()) != k)
            throw ConfigError("hmm.labels: must hold one label per state (" + std::to_string(k) + ")");
        for (const json::Value& e : lb->as_array()) {
            if (!e.is_string() || e.as_string().empty())
                throw ConfigError("hmm.labels: each label must be a non-empty string");
            p.labels.push_back(e.as_string());
        }
    }

    const auto& fills = *section(root, "", "fills");
    p.fill_k = state_array(fills, "fills", "k", k, 0, kInf, true);
    p.fill_A = state_array(fills, "fills", "A", k, 0, kInf, true);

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

    if (const json::Value* fit = root.find("fit")) {
        if (!fit->is_object()) throw ConfigError("fit: must be an object");
    }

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

inline Params parse_params_text(const std::string& text) { return parse_params(json::parse(text)); }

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
