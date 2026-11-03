#pragma once
// Tiny test harness: TEST(name) registers a test, CHECK / CHECK_NEAR record failures.
// One test file per engine header; test_main.cpp runs them all.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace ares_test {

inline int g_failures = 0;
inline int g_checks = 0;

struct Test {
    const char* name;
    void (*fn)();
};

inline std::vector<Test>& registry() {
    static std::vector<Test> tests;
    return tests;
}

// Runs during static initialisation, so it must not throw (cert-err58-cpp):
// running out of memory while registering tests aborts the test run.
struct Register {
    Register(const char* name, void (*fn)()) noexcept {
        try {
            registry().push_back({name, fn});
        } catch (...) {
            std::abort();
        }
    }
};

inline void check(bool ok, const char* expr, const char* file, int line) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL %s:%d: %s\n", file, line, expr);
    }
}

inline void check_near(double a, double b, double tol, const char* expr, const char* file, int line) {
    ++g_checks;
    if (!(std::fabs(a - b) <= tol)) {
        ++g_failures;
        std::printf("  FAIL %s:%d: %s (%.12g vs %.12g)\n", file, line, expr, a, b);
    }
}

// Repository files (config, contract fixtures) for contract tests.
inline std::string repo_file(const std::string& rel) {
    std::ifstream f(std::string(ARES_REPO_ROOT) + "/" + rel, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

}  // namespace ares_test

#define CHECK(c) ::ares_test::check((c), #c, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) ::ares_test::check_near((a), (b), (tol), #a " ~ " #b, __FILE__, __LINE__)
#define TEST(name)                                        \
    static void name();                                   \
    static ::ares_test::Register reg_##name(#name, name); \
    static void name()
