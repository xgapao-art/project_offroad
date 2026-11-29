#pragma once

#include <array>
#include <cstdint>

namespace offroad::renderer {

/// Column-major 4x4 matrix multiplication: result = a * b.
[[nodiscard]]
std::array<float, 16> mulMat4(
    const std::array<float, 16>& a,
    const std::array<float, 16>& b
) noexcept;

/// Right-handed look-at view matrix (+Y up, -Z forward).
[[nodiscard]]
std::array<float, 16> lookAt(
    const std::array<float, 3>& eye,
    const std::array<float, 3>& target,
    const std::array<float, 3>& up
) noexcept;

/// Right-handed Vulkan perspective projection matrix with Y-flip and [0, 1] depth.
[[nodiscard]]
std::array<float, 16> perspectiveVulkan(
    float fovYRadians,
    float aspect,
    float nearZ,
    float farZ
) noexcept;

/// Right-handed Vulkan orthographic projection matrix with Y-flip and [0, 1] depth.
[[nodiscard]]
std::array<float, 16> orthographicVulkan(
    float left,
    float right,
    float bottom,
    float top,
    float nearZ,
    float farZ
) noexcept;

/// Builds a texel-snapped directional light view-projection matrix centered on `focusWorldPos`.
[[nodiscard]]
std::array<float, 16> computeDirectionalShadowViewProj(
    const std::array<float, 3>& focusWorldPos,
    const std::array<float, 3>& sunDirectionNormalized,
    float halfExtent = 72.0f,
    float sunDistance = 100.0f,
    float nearZ = 1.0f,
    float farZ = 240.0f,
    std::uint32_t shadowMapResolution = 2048u
) noexcept;

} // namespace offroad::renderer
