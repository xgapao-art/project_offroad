#include "renderer/StaticMeshMath.hpp"

#include <array>
#include <cmath>
#include <iostream>

using namespace offroad::renderer;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

bool approx(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

std::array<float, 4> transformVec4(const std::array<float, 16>& m, const std::array<float, 4>& v) {
    std::array<float, 4> out{};
    for (int row = 0; row < 4; ++row) {
        out[static_cast<std::size_t>(row)] =
            m[static_cast<std::size_t>(0 * 4 + row)] * v[0] +
            m[static_cast<std::size_t>(1 * 4 + row)] * v[1] +
            m[static_cast<std::size_t>(2 * 4 + row)] * v[2] +
            m[static_cast<std::size_t>(3 * 4 + row)] * v[3];
    }
    return out;
}

void testMulMat4() {
    const std::array<float, 16> identity{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    const std::array<float, 16> translate{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        2.0f, 3.0f, 4.0f, 1.0f
    };
    const auto prod = mulMat4(identity, translate);
    for (std::size_t i = 0; i < 16; ++i) {
        CHECK(approx(prod[i], translate[i]));
    }
}

void testLookAtAndPerspectiveVulkan() {
    const auto view = lookAt({0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
    const auto viewTarget = transformVec4(view, {0.0f, 0.0f, 0.0f, 1.0f});
    CHECK(approx(viewTarget[0], 0.0f));
    CHECK(approx(viewTarget[1], 0.0f));
    CHECK(approx(viewTarget[2], -5.0f));
    CHECK(approx(viewTarget[3], 1.0f));

    constexpr float kFov45 = 3.14159265358979323846f * 0.25f;
    const auto proj = perspectiveVulkan(kFov45, 16.0f / 9.0f, 0.1f, 50.0f);
    // Vulkan Y-flip must make P[1][1] negative.
    CHECK(proj[5] < 0.0f);

    // Near plane maps to z_ndc = 0, far plane maps to z_ndc = 1.
    const auto nearClip = transformVec4(proj, {0.0f, 0.0f, -0.1f, 1.0f});
    CHECK(approx(nearClip[2] / nearClip[3], 0.0f));

    const auto farClip = transformVec4(proj, {0.0f, 0.0f, -50.0f, 1.0f});
    CHECK(approx(farClip[2] / farClip[3], 1.0f));

    // World +Y above target maps to negative Vulkan NDC Y (top of screen).
    const auto vp = mulMat4(proj, view);
    const auto topClip = transformVec4(vp, {0.0f, 1.0f, 0.0f, 1.0f});
    CHECK((topClip[1] / topClip[3]) < 0.0f);
}

void testOrthographicVulkan() {
    const auto ortho = orthographicVulkan(-10.0f, 10.0f, -10.0f, 10.0f, 1.0f, 101.0f);
    const auto nearCenter = transformVec4(ortho, {0.0f, 0.0f, -1.0f, 1.0f});
    const auto farCenter = transformVec4(ortho, {0.0f, 0.0f, -101.0f, 1.0f});
    const auto topPoint = transformVec4(ortho, {0.0f, 10.0f, -51.0f, 1.0f});

    CHECK(approx(nearCenter[2], 0.0f));
    CHECK(approx(farCenter[2], 1.0f));
    CHECK(approx(topPoint[1], -1.0f)); // Vulkan Y-flip
}

} // namespace

int main() {
    testMulMat4();
    testLookAtAndPerspectiveVulkan();
    testOrthographicVulkan();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All static mesh math checks passed.\n";
    return 0;
}
