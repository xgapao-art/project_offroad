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
    const std::array<float, 3> eye{
        focusWorldPos[0] + sunDirectionNormalized[0] * sunDistance,
        focusWorldPos[1] + sunDirectionNormalized[1] * sunDistance,
        focusWorldPos[2] + sunDirectionNormalized[2] * sunDistance
    };
    const auto lightView = lookAt(eye, focusWorldPos, {0.0f, 1.0f, 0.0f});
    const auto lightProj = orthographicVulkan(
        -halfExtent,
        halfExtent,
        -halfExtent,
        halfExtent,
        nearZ,
        farZ
    );
    auto lightViewProj = mulMat4(lightProj, lightView);

    if (shadowMapResolution > 0u) {
        const float halfRes = 0.5f * static_cast<float>(shadowMapResolution);
        const float ndcX = lightViewProj[12];
        const float ndcY = lightViewProj[13];
        const float texelX = std::round(ndcX * halfRes) / halfRes;
        const float texelY = std::round(ndcY * halfRes) / halfRes;
        lightViewProj[12] += (texelX - ndcX);
        lightViewProj[13] += (texelY - ndcY);
    }

    return lightViewProj;
}

} // namespace offroad::renderer
