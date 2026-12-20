#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace jaw_test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

inline int& fail_count() {
    static int count = 0;
    return count;
}

inline std::string& current_test() {
    static std::string name;
    return name;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        registry().push_back({name, std::move(fn)});
    }
};

inline void check_true(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [%s] %s:%d: %s\n", current_test().c_str(), file, line, expr);
        ++fail_count();
    }
}

inline void check_near(float actual, float expected, float tol, const char* expr, const char* file, int line) {
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tol) {
        std::fprintf(stderr, "FAIL [%s] %s:%d: %s (actual=%.6f expected=%.6f tol=%.6f)\n",
                     current_test().c_str(), file, line, expr, actual, expected, tol);
        ++fail_count();
    }
}

inline int run_all() {
    int passed = 0;
    int failed = 0;
    for (const auto& t : registry()) {
        current_test() = t.name;
        const int before = fail_count();
        t.fn();
        if (fail_count() == before) {
            ++passed;
        } else {
            ++failed;
        }
    }
    std::printf("Tests: %d passed, %d failed, %d total\n", passed, failed, passed + failed);
    return failed == 0 ? 0 : 1;
}

} // namespace jaw_test

#define JAW_TEST(name)                                                       \
    static void jaw_test_fn_##name();                                        \
    static ::jaw_test::Registrar jaw_test_reg_##name(#name, jaw_test_fn_##name); \
    static void jaw_test_fn_##name()

#define JAW_CHECK(expr) ::jaw_test::check_true((expr), #expr, __FILE__, __LINE__)
#define JAW_NEAR(actual, expected, tol) \
    ::jaw_test::check_near((actual), (expected), (tol), #actual " ~= " #expected, __FILE__, __LINE__)
