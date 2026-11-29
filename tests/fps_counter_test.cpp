#include "renderer/FpsCounter.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::cerr << __FILE__ << ":" << __LINE__ << ": Check failed: "        \
                      << #expr << '\n';                                           \
            ++g_failures;                                                         \
        }                                                                         \
    } while (false)

void testRollingWindowAndCadence() {
    offroad::renderer::FpsCounter counter;
    CHECK(!counter.hasSample());
    CHECK(counter.fps() == 0);

    const auto t0 = offroad::renderer::FpsCounter::TimePoint{};

    // First frame at t0: still waiting for first 250ms display update interval.
    counter.recordFrame(t0);
    CHECK(!counter.hasSample());

    // 15 frames over 250ms -> ~60 FPS on first 250ms update.
    for (int i = 1; i <= 15; ++i) {
        const auto t = t0 + std::chrono::microseconds(i * 16667);
        counter.recordFrame(t);
    }
    CHECK(counter.hasSample());
    CHECK(counter.fps() >= 58 && counter.fps() <= 64);

    // Continue at 144 FPS for 1 second -> rolling window converges to ~144 FPS.
    const auto tBase = t0 + std::chrono::milliseconds(300);
    for (int i = 1; i <= 144; ++i) {
        const auto t = tBase + std::chrono::microseconds(i * 6944);
        counter.recordFrame(t);
    }
    CHECK(counter.fps() >= 140 && counter.fps() <= 148);

    counter.reset();
    CHECK(!counter.hasSample());
    CHECK(counter.fps() == 0);
}

} // namespace

int main() {
    testRollingWindowAndCadence();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All FpsCounter tests passed.\n";
    return 0;
}
