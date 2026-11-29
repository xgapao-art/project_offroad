#pragma once

#include "world/TerrainData.hpp"

#include <optional>
#include <string>

namespace offroad::world {

[[nodiscard]]
std::optional<TerrainData> generateTestTerrain(
    const TerrainConfig& config,
    std::string& error
);

} // namespace offroad::world
