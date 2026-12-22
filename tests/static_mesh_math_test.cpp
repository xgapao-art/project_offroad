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

void testFrustumAndShadowBoxCulling() {
    // 1. Perspective camera frustum: eye at (0, 2, 10) looking toward (0, 2, 0), near=0.5, far=100
    constexpr float kFov45 = 3.14159265358979323846f * 0.25f;
    const auto view = lookAt({0.0f, 2.0f, 10.0f}, {0.0f, 2.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
    const auto proj = perspectiveVulkan(kFov45, 16.0f / 9.0f, 0.5f, 100.0f);
    const auto frustum = extractFrustumPlanes(mulMat4(proj, view));

    // Inside center
    CHECK(isSphereInFrustum(frustum, {0.0f, 2.0f, 0.0f}, 1.0f));
    // Behind camera (z = 15, radius = 2 -> far behind near plane at z = 9.5)
    CHECK(!isSphereInFrustum(frustum, {0.0f, 2.0f, 15.0f}, 2.0f));
    // Beyond far plane (z = -95 -> distance 105 > 100)
    CHECK(!isSphereInFrustum(frustum, {0.0f, 2.0f, -95.0f}, 1.0f));
    // Far left / right outside frustum at z = 0 (distance 10 -> half-width ~7.36)
    CHECK(!isSphereInFrustum(frustum, {-20.0f, 2.0f, 0.0f}, 1.0f));
    CHECK(!isSphereInFrustum(frustum, {20.0f, 2.0f, 0.0f}, 1.0f));
    // Boundary intersection: sphere outside center at x = 8.5, but radius 2.5 overlaps frustum edge
    CHECK(isSphereInFrustum(frustum, {8.5f, 2.0f, 0.0f}, 2.5f));
    // Above / below frustum
    CHECK(!isSphereInFrustum(frustum, {0.0f, 18.0f, 0.0f}, 1.0f));
    CHECK(!isSphereInFrustum(frustum, {0.0f, -14.0f, 0.0f}, 1.0f));

    // 2. Directional shadow orthographic box culling (28 m half-extent around origin)
    constexpr float kLightDirLen = 0.99644368f;
    const std::array<float, 3> sunDir{
        -0.75f / kLightDirLen,
        0.40f / kLightDirLen,
        0.52f / kLightDirLen
    };
    const auto shadowVp = computeDirectionalShadowViewProj({0.0f, 0.0f, 0.0f}, sunDir, 28.0f);
    const auto shadowFrustum = extractFrustumPlanes(shadowVp);

    // Inside shadow box
    CHECK(isSphereInFrustum(shadowFrustum, {0.0f, 4.5f, 0.0f}, 8.5f));
    // Tall caster near shadow-box edge kept by generous 11 m caster padding
    CHECK(isSphereInFrustum(shadowFrustum, {32.0f, 4.5f, 0.0f}, 11.0f));
    // Far outside shadow box (75 m away) cleanly culled
    CHECK(!isSphereInFrustum(shadowFrustum, {75.0f, 4.5f, 75.0f}, 11.0f));
}

} // namespace

int main() {
    testMulMat4();
    testLookAtAndPerspectiveVulkan();
    testOrthographicVulkan();
    testFrustumAndShadowBoxCulling();

    {
        constexpr float kLightDirLen = 0.99644368f;
        const std::array<float, 3> sunDir{
            -0.75f / kLightDirLen,
            0.40f / kLightDirLen,
            0.52f / kLightDirLen
        };
        const std::array<float, 3> movedVehPos{40.0f, 12.0f, -30.0f};
        const auto lightViewProj = offroad::renderer::computeDirectionalShadowViewProj(
            movedVehPos,
            sunDir
        );

        auto projectPoint = [&](const std::array<float, 3>& p) -> std::array<float, 3> {
            const float x = lightViewProj[0] * p[0] + lightViewProj[4] * p[1] + lightViewProj[8] * p[2] + lightViewProj[12];
            const float y = lightViewProj[1] * p[0] + lightViewProj[5] * p[1] + lightViewProj[9] * p[2] + lightViewProj[13];
            const float z = lightViewProj[2] * p[0] + lightViewProj[6] * p[1] + lightViewProj[10] * p[2] + lightViewProj[14];
            return {x * 0.5f + 0.5f, y * 0.5f + 0.5f, z};
        };

        const auto vehUvZ = projectPoint(movedVehPos);
        CHECK(vehUvZ[0] >= 0.0f && vehUvZ[0] <= 1.0f);
        CHECK(vehUvZ[1] >= 0.0f && vehUvZ[1] <= 1.0f);
        CHECK(vehUvZ[2] >= 0.0f && vehUvZ[2] <= 1.0f);

        // Projected shadow landing point on y = 0 terrain along -sunDir
        const float tGround = movedVehPos[1] / sunDir[1];
        const std::array<float, 3> groundShadowPos{
            movedVehPos[0] - sunDir[0] * tGround,
            0.0f,
            movedVehPos[2] - sunDir[2] * tGround
        };
        const auto groundUvZ = projectPoint(groundShadowPos);
        CHECK(groundUvZ[0] >= 0.0f && groundUvZ[0] <= 1.0f);
        CHECK(groundUvZ[1] >= 0.0f && groundUvZ[1] <= 1.0f);
        CHECK(groundUvZ[2] >= 0.0f && groundUvZ[2] <= 1.0f);
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All static mesh math checks passed.\n";
    return 0;
}
