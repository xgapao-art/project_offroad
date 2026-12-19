#pragma once

#include "assets/AssetModel.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace offroad::world {

struct BoulderConfig {
    std::uint32_t seed = 4242u;
    std::uint32_t subdivisions = 2u;
    float radius_x = 2.05f;
    float radius_y = 1.25f;
    float radius_z = 1.75f;
    float bottom_flatten_y = -0.78f;
    float displacement_amp = 0.24f;
};

struct BoulderMeshData {
    std::vector<assets::AssetVertex> vertices;
    std::vector<std::uint32_t> indices;
    /// Exact displaced unique vertex positions used to construct a matching Jolt ConvexHullShape.
    std::vector<std::array<float, 3>> collision_vertices;
    assets::BoundingBox bounds;
};

[[nodiscard]]
BoulderMeshData buildProceduralBoulderMesh(const BoulderConfig& config = {}) noexcept;

} // namespace offroad::world
