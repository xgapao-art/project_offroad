#pragma once

#include "assets/AssetModel.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace offroad::vehicle {

/// Maintains a vehicle's root transform separately from its GLB node hierarchy
/// so per-node local transforms (e.g. wheels) can be updated dynamically each frame.
class VehicleHierarchy {
public:
    explicit VehicleHierarchy(offroad::assets::Asset asset);

    void setRootPosition(const std::array<float, 3>& position) noexcept;
    void setRootMatrix(const std::array<float, 16>& matrix) noexcept;

    void setNodeWorldMatrixOverride(
        std::size_t nodeIndex,
        const std::array<float, 16>& worldMatrix
    );
    void clearNodeWorldMatrixOverrides() noexcept;

    void updateWorldTransforms();

    [[nodiscard]]
    const offroad::assets::Asset& asset() const noexcept;

    [[nodiscard]]
    const std::array<float, 16>& rootMatrix() const noexcept;

    [[nodiscard]]
    std::array<float, 3> rootPosition() const noexcept;

    [[nodiscard]]
    std::optional<std::size_t> findNodeIndex(std::string_view name) const noexcept;

    [[nodiscard]]
    const std::array<float, 16>& nodeWorldMatrix(std::size_t nodeIndex) const noexcept;

    /// Computes the lowest local-space Y coordinate among the four main wheel nodes
    /// (Wheel_FL, Wheel_FR, Wheel_RL, Wheel_RR) in vehicle root space.
    [[nodiscard]]
    std::optional<float> computeMainWheelsMinY() const noexcept;

private:
    void updateNodeRecursive(std::size_t nodeIndex, const std::array<float, 16>& parentWorld);

    offroad::assets::Asset asset_;
    std::array<float, 16> root_matrix_{};
    std::vector<std::array<float, 16>> world_matrices_;
    std::vector<std::optional<std::array<float, 16>>> world_matrix_overrides_;
};

} // namespace offroad::vehicle
