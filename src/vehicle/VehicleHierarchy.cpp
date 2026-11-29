#include "vehicle/VehicleHierarchy.hpp"

#include "renderer/StaticMeshMath.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace offroad::vehicle {

namespace {

constexpr std::array<float, 16> kIdentityMatrix{
    1.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 1.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 1.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 1.0f
};

} // namespace

VehicleHierarchy::VehicleHierarchy(offroad::assets::Asset asset)
    : asset_(std::move(asset))
    , root_matrix_(kIdentityMatrix)
    , world_matrices_(asset_.nodes.size(), kIdentityMatrix)
    , world_matrix_overrides_(asset_.nodes.size(), std::nullopt) {
    updateWorldTransforms();
}

void VehicleHierarchy::setRootPosition(const std::array<float, 3>& position) noexcept {
    root_matrix_ = kIdentityMatrix;
    root_matrix_[12] = position[0];
    root_matrix_[13] = position[1];
    root_matrix_[14] = position[2];
}

void VehicleHierarchy::setRootMatrix(const std::array<float, 16>& matrix) noexcept {
    root_matrix_ = matrix;
}

void VehicleHierarchy::setNodeWorldMatrixOverride(
    std::size_t nodeIndex,
    const std::array<float, 16>& worldMatrix
) {
    if (world_matrix_overrides_.size() != asset_.nodes.size()) {
        world_matrix_overrides_.assign(asset_.nodes.size(), std::nullopt);
    }
    if (nodeIndex < world_matrix_overrides_.size()) {
        world_matrix_overrides_[nodeIndex] = worldMatrix;
    }
}

void VehicleHierarchy::clearNodeWorldMatrixOverrides() noexcept {
    std::fill(world_matrix_overrides_.begin(), world_matrix_overrides_.end(), std::nullopt);
}

void VehicleHierarchy::updateWorldTransforms() {
    if (world_matrices_.size() != asset_.nodes.size()) {
        world_matrices_.assign(asset_.nodes.size(), kIdentityMatrix);
    }
    if (world_matrix_overrides_.size() != asset_.nodes.size()) {
        world_matrix_overrides_.assign(asset_.nodes.size(), std::nullopt);
    }

    if (!asset_.root_nodes.empty()) {
        for (std::size_t rootIdx : asset_.root_nodes) {
            updateNodeRecursive(rootIdx, root_matrix_);
        }
    } else if (!asset_.nodes.empty()) {
        updateNodeRecursive(0, root_matrix_);
    }
}

void VehicleHierarchy::updateNodeRecursive(
    std::size_t nodeIndex,
    const std::array<float, 16>& parentWorld
) {
    if (nodeIndex >= asset_.nodes.size()) {
        return;
    }

    const auto& node = asset_.nodes[nodeIndex];
    const auto world = (nodeIndex < world_matrix_overrides_.size() &&
                        world_matrix_overrides_[nodeIndex].has_value())
        ? *world_matrix_overrides_[nodeIndex]
        : offroad::renderer::mulMat4(
              parentWorld,
              offroad::assets::toLocalMatrix(node.transform)
          );
    world_matrices_[nodeIndex] = world;

    for (std::size_t childIdx : node.children) {
        updateNodeRecursive(childIdx, world);
    }
}

const offroad::assets::Asset& VehicleHierarchy::asset() const noexcept {
    return asset_;
}

const std::array<float, 16>& VehicleHierarchy::rootMatrix() const noexcept {
    return root_matrix_;
}

std::array<float, 3> VehicleHierarchy::rootPosition() const noexcept {
    return {root_matrix_[12], root_matrix_[13], root_matrix_[14]};
}

std::optional<std::size_t> VehicleHierarchy::findNodeIndex(std::string_view name) const noexcept {
    for (std::size_t i = 0; i < asset_.nodes.size(); ++i) {
        if (asset_.nodes[i].name == name) {
            return i;
        }
    }
    return std::nullopt;
}

const std::array<float, 16>& VehicleHierarchy::nodeWorldMatrix(
    std::size_t nodeIndex
) const noexcept {
    if (nodeIndex >= world_matrices_.size()) {
        return kIdentityMatrix;
    }
    return world_matrices_[nodeIndex];
}

std::optional<float> VehicleHierarchy::computeMainWheelsMinY() const noexcept {
    static constexpr std::array<std::string_view, 4> kWheelNames{
        "Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"
    };

    float minY = std::numeric_limits<float>::max();
    bool foundAny = false;

    for (std::string_view wheelName : kWheelNames) {
        const auto nodeIdx = findNodeIndex(wheelName);
        if (!nodeIdx.has_value()) {
            continue;
        }
        const auto& node = asset_.nodes[*nodeIdx];
        if (!node.mesh_index.has_value() || *node.mesh_index >= asset_.meshes.size()) {
            continue;
        }

        const auto localMat = offroad::assets::toLocalMatrix(node.transform);
        const float hubY = localMat[13];
        const auto& mesh = asset_.meshes[*node.mesh_index];
        for (const auto& prim : mesh.primitives) {
            if (!prim.bounds.valid) {
                continue;
            }
            minY = std::min(minY, hubY + prim.bounds.min[1]);
            foundAny = true;
        }
    }

    if (!foundAny) {
        return std::nullopt;
    }
    return minY;
}

} // namespace offroad::vehicle
