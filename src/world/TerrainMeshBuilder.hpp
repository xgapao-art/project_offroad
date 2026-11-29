#pragma once

#include "assets/AssetModel.hpp"
#include "world/TerrainData.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::world {

struct TerrainMeshRegion {
    std::uint32_t start_x = 0;
    std::uint32_t start_z = 0;
    std::uint32_t quad_count_x = 0;
    std::uint32_t quad_count_z = 0;
};

struct TerrainMeshData {
    std::vector<offroad::assets::AssetVertex> vertices;
    std::vector<std::uint32_t> indices;
    offroad::assets::BoundingBox bounds;
};

[[nodiscard]]
std::optional<TerrainMeshData> buildTerrainMesh(
    const TerrainData& terrain,
    std::string& error
);

[[nodiscard]]
std::optional<TerrainMeshData> buildTerrainMeshRegion(
    const TerrainData& terrain,
    const TerrainMeshRegion& region,
    std::string& error
);

} // namespace offroad::world
