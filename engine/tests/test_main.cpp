#include <cstdio>

#include "harness.hpp"

int main() {
    for (auto& t : ares_test::registry()) {
        const int before = ares_test::g_failures;
        t.fn();
        std::printf("%s %s\n", ares_test::g_failures == before ? "[ ok ]" : "[FAIL]", t.name);
    }
    std::printf("\n%d checks, %d failures, %zu tests\n", ares_test::g_checks, ares_test::g_failures,
                ares_test::registry().size());
    return ares_test::g_failures == 0 ? 0 : 1;
}
