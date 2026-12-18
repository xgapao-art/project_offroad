#include "world/DirtClodSystem.hpp"
#include "world/LagoonIceSystem.hpp"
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

    // 5. Verify SurfaceMaterialSample::blend() interpolation and clamping
    SurfaceMaterialSample matA{};
    matA.base_color = {0.20f, 0.10f, 0.05f};
    matA.size_scale = 1.0f;
    matA.flatten_y = 1.0f;
    matA.air_drag = 0.40f;
    matA.bounce = 0.20f;
    matA.spawn_rate_scale = 1.0f;

    SurfaceMaterialSample matB{};
    matB.base_color = {0.80f, 0.90f, 0.95f};
    matB.size_scale = 0.60f;
    matB.flatten_y = 0.30f;
    matB.air_drag = 1.60f;
    matB.bounce = 0.60f;
    matB.spawn_rate_scale = 2.0f;

    const auto mid = blend(matA, matB, 0.5f);
    assert(std::abs(mid.base_color[0] - 0.50f) < 1.0e-5f);
    assert(std::abs(mid.base_color[1] - 0.50f) < 1.0e-5f);
    assert(std::abs(mid.base_color[2] - 0.50f) < 1.0e-5f);
    assert(std::abs(mid.size_scale - 0.80f) < 1.0e-5f);
    assert(std::abs(mid.flatten_y - 0.65f) < 1.0e-5f);
    assert(std::abs(mid.air_drag - 1.00f) < 1.0e-5f);
    assert(std::abs(mid.bounce - 0.40f) < 1.0e-5f);
    assert(std::abs(mid.spawn_rate_scale - 1.50f) < 1.0e-5f);
    assert(std::abs(blend(matA, matB, 2.0f).base_color[0] - matB.base_color[0]) < 1.0e-5f);

    // 6. Verify surface resolver layers (soil, sand, ice) and surface-agnostic debris emission
    const auto soilSample = sampleGroundSurfaceAt(0.0f, 0.0f, &(*terrain), false);
    const auto sandSample = sampleGroundSurfaceAt(0.0f, -55.0f, &(*terrain), false);
    const auto iceSample = sampleGroundSurfaceAt(-18.0f, 20.0f, &(*terrain), true);
    assert(sandSample.base_color[0] > soilSample.base_color[0] + 0.30f);
    assert(iceSample.base_color[2] > 0.90f && iceSample.flatten_y < 0.45f && iceSample.bounce > 0.40f);

    // Mock custom snow-like material without any enum entry
    SurfaceMaterialSample snowLike{};
    snowLike.base_color = {0.95f, 0.97f, 0.99f};
    snowLike.color_jitter = 0.01f;
    snowLike.size_scale = 0.85f;
    snowLike.flatten_y = 0.25f;
    snowLike.air_drag = 1.85f;
    snowLike.bounce = 0.05f;
    snowLike.spawn_rate_scale = 2.0f;

    DirtClodUpdateInput surfIn{};
    surfIn.valid = true;
    surfIn.paused = false;
    surfIn.terrain = &(*terrain);
    surfIn.wheels[0].has_contact = true;
    surfIn.wheels[0].frozen_in_ice = false;
    surfIn.wheels[0].world_pos = {0.0f, terrain->sampleHeight(0.0f, 0.0f), 0.0f};
    surfIn.wheels[0].angular_velocity_rad_s = 14.0f;
    surfIn.wheels[0].longitudinal_world = {0.0f, 0.0f, -1.0f};
    surfIn.wheels[0].wheel_velocity_mps = {0.0f, 0.0f, 0.0f};
    surfIn.wheels[0].surface = snowLike;

    for (int step = 0; step < 12; ++step) {
        clodSystem.update(surfIn, 0.02f);
    }
    assert(clodSystem.activeFragmentCount() > 0);
    bool verifiedSnowFrag = false;
    for (const auto& f : clodSystem.fragments()) {
        if (!f.active) continue;
        verifiedSnowFrag = true;
        assert(f.color[0] >= 0.93f && f.color[2] >= 0.97f);
        assert(std::abs(f.air_drag - 1.85f) < 1.0e-5f);
        assert(std::abs(f.bounce - 0.05f) < 1.0e-5f);
        assert(f.base_scale[1] < f.base_scale[0] * 0.55f);
        break;
    }
    assert(verifiedSnowFrag);

    // 7. Frozen non-spinning wheel spawns zero debris
    clodSystem.reset();
    DirtClodUpdateInput frozenIn{};
    frozenIn.valid = true;
    frozenIn.paused = false;
    frozenIn.terrain = &(*terrain);
    frozenIn.wheels[0].has_contact = true;
    frozenIn.wheels[0].frozen_in_ice = true;
    frozenIn.wheels[0].world_pos = {-18.0f, terrain->sampleHeight(-18.0f, 20.0f), 20.0f};
    frozenIn.wheels[0].angular_velocity_rad_s = 0.0f;
    frozenIn.wheels[0].surface = iceSample;
    for (int step = 0; step < 30; ++step) {
        clodSystem.update(frozenIn, 0.02f);
    }
    assert(clodSystem.activeFragmentCount() == 0);

    // 8. Uniform brightness jitter preserves RGB channel ratios (no pink/green hue drift)
    clodSystem.reset();
    DirtClodUpdateInput soilHueIn{};
    soilHueIn.valid = true;
    soilHueIn.paused = false;
    soilHueIn.terrain = &(*terrain);
    soilHueIn.wheels[0].has_contact = true;
    soilHueIn.wheels[0].world_pos = {0.0f, terrain->sampleHeight(0.0f, 0.0f), 0.0f};
    soilHueIn.wheels[0].angular_velocity_rad_s = 16.0f;
    soilHueIn.wheels[0].surface = soilSample;
    for (int step = 0; step < 20; ++step) {
        clodSystem.update(soilHueIn, 0.02f);
    }
    assert(clodSystem.activeFragmentCount() > 0);
    const float baseRG = soilSample.base_color[0] / soilSample.base_color[1];
    const float baseGB = soilSample.base_color[1] / soilSample.base_color[2];
    for (const auto& f : clodSystem.fragments()) {
        if (!f.active) continue;
        assert(f.color[0] > f.color[1] && f.color[1] > f.color[2]);
        assert(std::abs((f.color[0] / f.color[1]) - baseRG) < 1.0e-4f);
        assert(std::abs((f.color[1] / f.color[2]) - baseGB) < 1.0e-4f);
    }

    // 9. sampleGroundSurfaceAt() returns pale icy blue-white sample when intact ice is present, even if onIce flickers false
    LagoonIceSystem iceSys;
    iceSys.configure(terrain->config.lagoon, &(*terrain));
    iceSys.setUniformThickness(0.18f);
    const auto flickerIce = sampleGroundSurfaceAt(
        terrain->config.lagoon.center_x,
        terrain->config.lagoon.center_z,
        &(*terrain),
        false,
        &iceSys
    );
    assert(std::abs(flickerIce.base_color[0] - 0.84f) < 1.0e-4f);
    assert(std::abs(flickerIce.base_color[1] - 0.90f) < 1.0e-4f);
    assert(std::abs(flickerIce.base_color[2] - 0.96f) < 1.0e-4f);
    assert(flickerIce.flatten_y < 0.45f && flickerIce.bounce > 0.45f);

    // 10. Forward-spinning wheel ejects strictly backward (+Z) in a narrow cone;
    //     reverse-spinning wheel ejects strictly forward (-Z).
    clodSystem.reset();
    DirtClodUpdateInput fwdSpinIn{};
    fwdSpinIn.valid = true;
    fwdSpinIn.paused = false;
    fwdSpinIn.terrain = &(*terrain);
    fwdSpinIn.wheels[0].has_contact = true;
    fwdSpinIn.wheels[0].world_pos = {0.0f, terrain->sampleHeight(0.0f, 0.0f), 0.0f};
    fwdSpinIn.wheels[0].angular_velocity_rad_s = 18.0f;
    fwdSpinIn.wheels[0].longitudinal_world = {0.0f, 0.0f, -1.0f};
    fwdSpinIn.wheels[0].wheel_velocity_mps = {0.0f, 0.0f, -1.0f};
    fwdSpinIn.wheels[0].surface = soilSample;
    for (int step = 0; step < 12; ++step) {
        clodSystem.update(fwdSpinIn, 0.02f);
    }
    std::size_t fwdCount = 0;
    float sumBackZ = 0.0f;
    float sumAbsLatX = 0.0f;
    for (const auto& f : clodSystem.fragments()) {
        if (!f.active) continue;
        ++fwdCount;
        assert(f.vel[2] > 0.5f);
        assert(f.vel[1] > 0.0f);
        sumBackZ += f.vel[2];
        sumAbsLatX += std::abs(f.vel[0]);
    }
    assert(fwdCount > 0);
    assert(sumAbsLatX < sumBackZ * 0.28f);

    clodSystem.reset();
    DirtClodUpdateInput revSpinIn = fwdSpinIn;
    revSpinIn.wheels[0].angular_velocity_rad_s = -18.0f;
    revSpinIn.wheels[0].wheel_velocity_mps = {0.0f, 0.0f, 1.0f};
    for (int step = 0; step < 12; ++step) {
        clodSystem.update(revSpinIn, 0.02f);
    }
    std::size_t revCount = 0;
    for (const auto& f : clodSystem.fragments()) {
        if (!f.active) continue;
        ++revCount;
        assert(f.vel[2] < -0.5f);
    }
    assert(revCount > 0);

    // 11. Fragment launched into VehicleColliderOBB is pushed outside and bounces off the face normal
    clodSystem.reset();
    DirtClodUpdateInput obbIn{};
    obbIn.valid = true;
    obbIn.paused = false;
    obbIn.terrain = &(*terrain);
    obbIn.wheels[0].has_contact = true;
    obbIn.wheels[0].world_pos = {0.0f, 0.5f, 0.0f};
    obbIn.wheels[0].angular_velocity_rad_s = 20.0f;
    obbIn.wheels[0].longitudinal_world = {0.0f, 0.0f, -1.0f};
    obbIn.wheels[0].surface = iceSample; // bounce = 0.55
    for (int step = 0; step < 6; ++step) {
        clodSystem.update(obbIn, 0.02f);
    }
    assert(clodSystem.activeFragmentCount() > 0);
    obbIn.wheels[0].has_contact = false;
    obbIn.vehicle_obb.valid = true;
    obbIn.vehicle_obb.center = {0.0f, 1.2f, 2.5f};
    obbIn.vehicle_obb.half_extents = {1.0f, 1.2f, 1.5f}; // front face at Z = 1.0
    bool observedObbBounce = false;
    for (int step = 0; step < 40; ++step) {
        clodSystem.update(obbIn, 0.016f);
        for (const auto& f : clodSystem.fragments()) {
            if (!f.active) continue;
            // Must never remain inside the OBB
            const bool insideObb =
                std::abs(f.pos[0] - obbIn.vehicle_obb.center[0]) < obbIn.vehicle_obb.half_extents[0] &&
                std::abs(f.pos[1] - obbIn.vehicle_obb.center[1]) < obbIn.vehicle_obb.half_extents[1] &&
                std::abs(f.pos[2] - obbIn.vehicle_obb.center[2]) < obbIn.vehicle_obb.half_extents[2];
            assert(!insideObb);
            if (f.vel[2] < -0.5f) {
                observedObbBounce = true;
            }
        }
    }
    assert(observedObbBounce);

    std::cout << "World.DirtClod tests passed (" << clods.size() << " clods, "
              << spawnedFrags << " fragments spawned on shatter).\n";
    return 0;
}
