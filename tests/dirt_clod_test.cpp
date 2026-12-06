#include "world/DirtClodSystem.hpp"
#include "world/TerrainGenerator.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

int main() {
    using namespace offroad::world;

    // 1. Verify 4 distinct procedural clod mesh variants
    const auto meshes = buildProceduralDirtClodMeshes(0x434C4F44u);
    for (std::size_t i = 0; i < meshes.size(); ++i) {
        assert(!meshes[i].vertices.empty());
        assert(!meshes[i].indices.empty());
        assert(meshes[i].indices.size() % 3 == 0);
        for (const auto& v : meshes[i].vertices) {
            const float nLen = std::sqrt(
                v.normal[0] * v.normal[0] +
                v.normal[1] * v.normal[1] +
                v.normal[2] * v.normal[2]
            );
            assert(std::abs(nLen - 1.0f) < 1.0e-3f);
        }
    }
    assert(meshes[0].vertices[0].position[0] != meshes[1].vertices[0].position[0]);

    // 2. Generate terrain with lagoon and populate clods on solid ground
    TerrainConfig tCfg{};
    std::string err;
    const auto terrain = generateTestTerrain(tCfg, err);
    assert(terrain.has_value());

    DirtClodSystem clodSystem{};
    clodSystem.populate(*terrain, {0.0f, 0.0f});
    const auto& clods = clodSystem.clods();
    assert(clods.size() >= 220 && clods.size() <= 300);
    assert(clodSystem.intactClodCount() == clods.size());

    std::array<std::size_t, 4> variantCounts{};
    const float minAllowedY = terrain->config.lagoon.water_level_y + clodSystem.config().water_clearance_m;
    for (const auto& c : clods) {
        assert(!c.shattered);
        assert(c.radius_m >= 0.08f && c.radius_m <= 0.25f);
        assert(c.roughness >= 0.88f && c.roughness <= 0.96f);
        assert(c.mesh_variant < 4);
        ++variantCounts[c.mesh_variant];
        const float groundH = terrain->sampleHeight(c.pos[0], c.pos[2]);
        assert(groundH > minAllowedY);
        assert(std::abs(c.pos[1] - (groundH - c.radius_m * 0.05f)) < 1.0e-4f);
    }
    for (std::size_t v = 0; v < 4; ++v) {
        assert(variantCounts[v] > 0);
    }

    // 3. Drive wheel 2 (RL) over the first clod and verify shatter + fragment spawn
    const DirtClod targetClod = clods[0];
    DirtClodUpdateInput input{};
    input.valid = true;
    input.paused = false;
    input.terrain = &(*terrain);
    input.wheels[2].has_contact = true;
    input.wheels[2].world_pos = targetClod.pos;
    input.wheels[2].angular_velocity_rad_s = 12.0f;
    input.wheels[2].longitudinal_world = {0.0f, 0.0f, -1.0f};
    input.wheels[2].wheel_velocity_mps = {0.0f, 0.0f, -4.5f};

    clodSystem.update(input, 0.016f);
    assert(clodSystem.intactClodCount() == clods.size() - 1);
    assert(clodSystem.lastShatterEvents().size() == 1);
    assert(clodSystem.lastShatterEvents()[0].wheel_index == 2);
    const std::size_t spawnedFrags = clodSystem.activeFragmentCount();
    assert(spawnedFrags >= 14 && spawnedFrags <= 24);

    // Move wheel away and step ballistic simulation until all fragments expire
    input.wheels[2].has_contact = false;
    bool observedRise = false;
    for (const auto& f : clodSystem.fragments()) {
        if (f.active && f.pos[1] > targetClod.pos[1] + 0.01f) {
            observedRise = true;
            break;
        }
    }
    assert(observedRise);

    for (int step = 0; step < 80; ++step) {
        clodSystem.update(input, 0.05f);
    }
    assert(clodSystem.activeFragmentCount() == 0);

    // 4. Verify reset restores all clods
    clodSystem.reset();
    assert(clodSystem.intactClodCount() == clods.size());
    assert(clodSystem.activeFragmentCount() == 0);

    std::cout << "World.DirtClod tests passed (" << clods.size() << " clods, "
              << spawnedFrags << " fragments spawned on shatter).\n";
    return 0;
}
