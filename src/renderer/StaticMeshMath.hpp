#pragma once

#include <array>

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

} // namespace offroad::renderer
