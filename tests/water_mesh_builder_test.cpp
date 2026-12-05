#include "world/TerrainGenerator.hpp"
#include "world/WaterMeshBuilder.hpp"

#include <cmath>
#include <iostream>
#include <string>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::cerr << __FILE__ << ":" << __LINE__ << ": Check failed: "        \
                      << #expr << '\n';                                           \
            ++g_failures;                                                         \
        }                                                                         \
    } while (false)

void testWaterMeshBuilder() {
    std::string error;
    const offroad::world::TerrainData invalidTerrain{};
    const offroad::world::WaterLagoonConfig lagoon{};

    CHECK(!offroad::world::buildWaterMesh(invalidTerrain, lagoon, 16, error).has_value());
    CHECK(!error.empty());

    const auto terrain = offroad::world::generateTestTerrain(offroad::world::TerrainConfig{}, error);
    CHECK(terrain.has_value());

    CHECK(!offroad::world::buildWaterMesh(*terrain, lagoon, 0, error).has_value());

    auto badCfg = lagoon;
    badCfg.world_size_x = -1.0f;
    CHECK(!offroad::world::buildWaterMesh(*terrain, badCfg, 16, error).has_value());

    const auto mesh = offroad::world::buildWaterMesh(*terrain, lagoon, 32, error);
    CHECK(mesh.has_value());
    CHECK(error.empty());
    CHECK(mesh->vertices.size() == 33u * 33u);
    CHECK(mesh->indices.size() == 32u * 32u * 6u);

    // Verify lagoon center has positive water depth (terrain below water_level_y)
    const float centerBedY = terrain->sampleHeight(lagoon.center_x, lagoon.center_z);
    CHECK(centerBedY < lagoon.water_level_y);

    // Verify vertex terrain_y matches TerrainData::sampleHeight
    for (std::size_t i = 0; i < mesh->vertices.size(); i += 37) {
        const auto& v = mesh->vertices[i];
        const float expectedY = terrain->sampleHeight(v.x, v.z);
        CHECK(std::abs(v.terrain_y - expectedY) < 1.0e-4f);
    }
}

} // namespace

int main() {
    testWaterMeshBuilder();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All WaterMeshBuilder tests passed.\n";
    return 0;
}
