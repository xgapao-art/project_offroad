#pragma once

#include "world/TerrainData.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::world {

struct WaterVertex {
    float x = 0.0f;
    float z = 0.0f;
    float terrain_y = 0.0f;
};

static_assert(sizeof(WaterVertex) == 12);

struct WaterMeshData {
    std::vector<WaterVertex> vertices;
    std::vector<std::uint32_t> indices;
};

[[nodiscard]]
std::optional<WaterMeshData> buildWaterMesh(
    const TerrainData& terrain,
    const WaterLagoonConfig& config,
    std::uint32_t subdivisions,
    std::string& error
);

} // namespace offroad::world
