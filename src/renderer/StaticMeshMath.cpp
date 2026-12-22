#include "renderer/StaticMeshMath.hpp"

#include <cmath>

namespace offroad::renderer {

namespace {

std::array<float, 3> subtractVec3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

float dotVec3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

std::array<float, 3> crossVec3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

std::array<float, 3> normalizeVec3(const std::array<float, 3>& v) noexcept {
    const float lenSq = dotVec3(v, v);
    if (lenSq <= 0.0f) {
        return {0.0f, 0.0f, 0.0f};
    }
    const float invLen = 1.0f / std::sqrt(lenSq);
    return {v[0] * invLen, v[1] * invLen, v[2] * invLen};
}

} // namespace

std::array<float, 16> mulMat4(
    const std::array<float, 16>& a,
    const std::array<float, 16>& b
) noexcept {
    std::array<float, 16> out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a[static_cast<std::size_t>(k * 4 + row)] *
                       b[static_cast<std::size_t>(col * 4 + k)];
            }
            out[static_cast<std::size_t>(col * 4 + row)] = sum;
        }
    }
    return out;
}

std::array<float, 16> lookAt(
    const std::array<float, 3>& eye,
    const std::array<float, 3>& target,
    const std::array<float, 3>& up
) noexcept {
    const auto f = normalizeVec3(subtractVec3(target, eye));
    const auto s = normalizeVec3(crossVec3(f, up));
    const auto u = crossVec3(s, f);

    return {
        s[0], u[0], -f[0], 0.0f,
        s[1], u[1], -f[1], 0.0f,
        s[2], u[2], -f[2], 0.0f,
        -dotVec3(s, eye), -dotVec3(u, eye), dotVec3(f, eye), 1.0f
    };
}

std::array<float, 16> perspectiveVulkan(
    float fovYRadians,
    float aspect,
    float nearZ,
    float farZ
) noexcept {
    const float halfTan = std::tan(fovYRadians * 0.5f);
    const float f = (halfTan > 0.0f) ? (1.0f / halfTan) : 1.0f;
    const float safeAspect = (aspect > 0.0f) ? aspect : 1.0f;
    const float denom = nearZ - farZ;
    const float a = (denom != 0.0f) ? (farZ / denom) : 0.0f;
    const float b = (denom != 0.0f) ? ((farZ * nearZ) / denom) : 0.0f;

    return {
        f / safeAspect, 0.0f, 0.0f, 0.0f,
        0.0f, -f, 0.0f, 0.0f,
        0.0f, 0.0f, a, -1.0f,
        0.0f, 0.0f, b, 0.0f
    };
}

std::array<float, 16> orthographicVulkan(
    float left,
    float right,
    float bottom,
    float top,
    float nearZ,
    float farZ
) noexcept {
    const float rl = (right != left) ? (right - left) : 1.0f;
    const float tb = (top != bottom) ? (top - bottom) : 1.0f;
    const float fn = (farZ != nearZ) ? (farZ - nearZ) : 1.0f;

    return {
        2.0f / rl, 0.0f, 0.0f, 0.0f,
        0.0f, -2.0f / tb, 0.0f, 0.0f,
        0.0f, 0.0f, -1.0f / fn, 0.0f,
        -(right + left) / rl, (top + bottom) / tb, -nearZ / fn, 1.0f
    };
}

std::array<float, 16> computeDirectionalShadowViewProj(
    const std::array<float, 3>& focusWorldPos,
    const std::array<float, 3>& sunDirectionNormalized,
    float halfExtent,
    float sunDistance,
    float nearZ,
    float farZ,
    std::uint32_t shadowMapResolution
) noexcept {
    // Fixed-orientation light view anchored at origin so rotation/scale never changes with vehicle motion
    const std::array<float, 3> eye{
        sunDirectionNormalized[0] * sunDistance,
        sunDirectionNormalized[1] * sunDistance,
        sunDirectionNormalized[2] * sunDistance
    };
    const auto lightView = lookAt(eye, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});

    // Transform focus position into light-space and snap X/Y to exact texel grid
    float centerX = lightView[0] * focusWorldPos[0] + lightView[4] * focusWorldPos[1] + lightView[8] * focusWorldPos[2] + lightView[12];
    float centerY = lightView[1] * focusWorldPos[0] + lightView[5] * focusWorldPos[1] + lightView[9] * focusWorldPos[2] + lightView[13];

    if (shadowMapResolution > 0u) {
        const float texelSize = (2.0f * halfExtent) / static_cast<float>(shadowMapResolution);
        centerX = std::floor(centerX / texelSize) * texelSize;
        centerY = std::floor(centerY / texelSize) * texelSize;
    }

    const auto lightProj = orthographicVulkan(
        centerX - halfExtent,
        centerX + halfExtent,
        centerY - halfExtent,
        centerY + halfExtent,
        nearZ,
        farZ
    );
    return mulMat4(lightProj, lightView);
}

FrustumPlanes extractFrustumPlanes(const std::array<float, 16>& m) noexcept {
    auto row = [&](int r) noexcept -> std::array<float, 4> {
        return {
            m[static_cast<std::size_t>(0 * 4 + r)],
            m[static_cast<std::size_t>(1 * 4 + r)],
            m[static_cast<std::size_t>(2 * 4 + r)],
            m[static_cast<std::size_t>(3 * 4 + r)]
        };
    };
    const auto r0 = row(0);
    const auto r1 = row(1);
    const auto r2 = row(2);
    const auto r3 = row(3);

    auto normalizePlane = [](const std::array<float, 4>& p) noexcept -> std::array<float, 4> {
        const float lenSq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if (lenSq <= 1.0e-12f) {
            return {0.0f, 0.0f, 0.0f, 1.0f};
        }
        const float invLen = 1.0f / std::sqrt(lenSq);
        return {p[0] * invLen, p[1] * invLen, p[2] * invLen, p[3] * invLen};
    };

    FrustumPlanes out{};
    // Left:   w + x >= 0
    out.planes[0] = normalizePlane({r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]});
    // Right:  w - x >= 0
    out.planes[1] = normalizePlane({r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]});
    // Bottom: w + y >= 0
    out.planes[2] = normalizePlane({r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]});
    // Top:    w - y >= 0
    out.planes[3] = normalizePlane({r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]});
    // Near (Vulkan [0, 1] depth): z >= 0
    out.planes[4] = normalizePlane({r2[0], r2[1], r2[2], r2[3]});
    // Far:    w - z >= 0
    out.planes[5] = normalizePlane({r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]});
    return out;
}

bool isSphereInFrustum(
    const FrustumPlanes& frustum,
    const std::array<float, 3>& center,
    float radius
) noexcept {
    const float safeR = (radius > 0.0f) ? radius : 0.0f;
    for (const auto& p : frustum.planes) {
        const float dist = p[0] * center[0] + p[1] * center[1] + p[2] * center[2] + p[3];
        if (dist < -safeR) {
            return false;
        }
    }
    return true;
}

} // namespace offroad::renderer
