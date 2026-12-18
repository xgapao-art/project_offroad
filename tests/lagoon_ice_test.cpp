#include "physics/PhysicsWorld.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/TerrainGenerator.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

int main() {
    using namespace offroad::world;
    using namespace offroad::physics;

    TerrainConfig tCfg{};
    std::string err;
    const auto terrain = generateTestTerrain(tCfg, err);
    assert(terrain.has_value());

    const auto& lagoon = terrain->config.lagoon;
    assert(lagoon.enabled);

    // Find a deep lagoon point (depth > 0.30 m) and a shallow shoreline point
    float deepX = lagoon.world_min_x + lagoon.world_size_x * 0.5f;
    float deepZ = lagoon.world_min_z + lagoon.world_size_z * 0.5f;
    float maxDepth = 0.0f;
    float shallowX = deepX;
    float shallowZ = deepZ;
    float minNonZeroDepth = 100.0f;
    for (int iz = 0; iz < 64; ++iz) {
        const float z = lagoon.world_min_z + (static_cast<float>(iz) + 0.5f) * (lagoon.world_size_z / 64.0f);
        for (int ix = 0; ix < 64; ++ix) {
            const float x = lagoon.world_min_x + (static_cast<float>(ix) + 0.5f) * (lagoon.world_size_x / 64.0f);
            const float d = lagoon.water_level_y - terrain->sampleHeight(x, z);
            if (d > maxDepth) {
                maxDepth = d;
                deepX = x;
                deepZ = z;
            }
            if (d > 0.045f && d < 0.09f && d < minNonZeroDepth) {
                minNonZeroDepth = d;
                shallowX = x;
                shallowZ = z;
            }
        }
    }
    assert(maxDepth > 0.30f);

    // 1. No ice forms at >= 0 C; -15 C freezes much faster than -2 C; depth clamping holds
    LagoonIceSystem iceMild;
    iceMild.configure(lagoon, &(*terrain));
    for (int i = 0; i < 120; ++i) {
        iceMild.update(10.0f, 0.1f);
        iceMild.update(0.0f, 0.1f);
    }
    assert(iceMild.sampleAt(deepX, deepZ).thickness_m == 0.0f);

    for (int i = 0; i < 60; ++i) { // 6s at -2 C stays thin & fragile
        iceMild.update(-2.0f, 0.1f);
    }
    const float mildThick = iceMild.sampleAt(deepX, deepZ).thickness_m;
    assert(mildThick > 0.015f && mildThick < 0.06f);
    assert(!iceMild.sampleAt(deepX, deepZ).supportsLoadKg(1900.0f));

    LagoonIceSystem iceCold;
    iceCold.configure(lagoon, &(*terrain));
    for (int i = 0; i < 60; ++i) { // 6s at -35 C reaches load-bearing (>= 16 cm)
        iceCold.update(-35.0f, 0.1f);
    }
    const float coldThick = iceCold.sampleAt(deepX, deepZ).thickness_m;
    assert(coldThick >= 0.16f && coldThick > mildThick * 3.0f);
    assert(iceCold.sampleAt(deepX, deepZ).supportsLoadKg(1900.0f));
    if (minNonZeroDepth < 0.10f) {
        const auto shallowSample = iceCold.sampleAt(shallowX, shallowZ);
        assert(shallowSample.thickness_m <= shallowSample.water_depth_m + 1.0e-5f);
        assert(shallowSample.grounded);
    }

    // 2. Gold's formula bearing capacity: thin (<15 cm) breaks under 1900 kg, thick (>=16 cm) supports
    iceCold.setUniformThickness(0.08f);
    assert(!iceCold.sampleAt(deepX, deepZ).supportsLoadKg(1900.0f));
    iceCold.setUniformThickness(0.17f);
    assert(iceCold.sampleAt(deepX, deepZ).supportsLoadKg(1900.0f));

    // 3. PhysicsWorld: strong ice supports 1900 kg vehicle at water_level_y with low grip;
    //    weak ice fractures into open-water wake and refreezes below 0 C; reset clears ice.
    PhysicsConfig pCfg{};
    auto world = PhysicsWorld::create(pCfg, err);
    assert(world.has_value());
    assert(world->createTerrainCollider(*terrain, err));

    WaterPhysicsConfig wpCfg{};
    wpCfg.enabled = true;
    wpCfg.water_level_y = lagoon.water_level_y;
    wpCfg.world_min_x = lagoon.world_min_x;
    wpCfg.world_min_z = lagoon.world_min_z;
    wpCfg.world_size_x = lagoon.world_size_x;
    wpCfg.world_size_z = lagoon.world_size_z;
    world->setWaterPhysicsConfig(wpCfg);
    world->setLagoonIceSystem(&iceCold);

    VehicleSuspensionConfig vCfg{};
    vCfg.chassis.initial_position = {deepX, lagoon.water_level_y + 0.45f, deepZ};
    assert(world->createSuspendedVehicle(vCfg, err));
    world->setPaused(false);

    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto supportedPos = world->chassisPosition();
    assert(supportedPos[1] >= lagoon.water_level_y - 0.10f);
    bool anyOnIce = false;
    for (std::size_t w = 0; w < 4; ++w) {
        anyOnIce = anyOnIce || world->isWheelOnIce(w);
    }
    assert(anyOnIce);

    // Now weaken ice to 5 cm and drive forward slowly: vehicle breaks through into water and creates an open-water wake
    iceCold.setUniformThickness(0.05f);
    world->setDriveTarget(0.20f);
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto breakPos = world->chassisPosition();
    const auto brokenSample = iceCold.sampleAt(breakPos[0], breakPos[2]);
    assert(brokenSample.in_domain);
    assert(brokenSample.water_depth_m > 0.05f);
    assert(brokenSample.intact_mask == 0.0f);
    assert(brokenSample.thickness_m == 0.0f);
    assert(breakPos[1] < supportedPos[1] - 0.05f);

    // Broken wake stays open water during refreeze delay (2.0 s), then heals slowly
    for (int i = 0; i < 20; ++i) {
        iceCold.update(-15.0f, 0.1f);
    }
    assert(iceCold.sampleAt(breakPos[0], breakPos[2]).intact_mask == 0.0f);

    for (int i = 0; i < 350; ++i) { // 35s more heals broken wake
        iceCold.update(-20.0f, 0.1f);
    }
    assert(iceCold.sampleAt(breakPos[0], breakPos[2]).intact_mask > 0.5f);
    assert(iceCold.sampleAt(breakPos[0], breakPos[2]).thickness_m > 0.02f);

    // 4. Stationary vehicle resting on thick ice (17 cm) at -5 C stays supported, then
    //    when air_temperature_c is raised above 0 C (+15 C), ice thins/sags, fractures,
    //    spawns chunks, and vehicle sinks below water_level_y.
    iceCold.setUniformThickness(0.17f);
    world->setDriveTarget(0.0f);
    world->setHandBrakeTarget(1.0f);
    vCfg.chassis.initial_position = {deepX, lagoon.water_level_y + 0.35f, deepZ};
    assert(world->createSuspendedVehicle(vCfg, err));
    world->setPaused(false);
    world->setLagoonIceSystem(&iceCold);
    for (int i = 0; i < 60; ++i) {
        iceCold.update(-5.0f, 1.0f / 60.0f);
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const float frozenY = world->chassisPosition()[1];
    assert(frozenY >= lagoon.water_level_y - 0.08f);

    // Raise temperature to +15 C until ice melts below ~15.4 cm bearing capacity
    for (int i = 0; i < 120; ++i) {
        iceCold.update(15.0f, 1.0f / 60.0f);
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto meltPos = world->chassisPosition();
    const auto meltedUnder = iceCold.sampleAt(meltPos[0], meltPos[2]);
    assert(meltedUnder.intact_mask == 0.0f);
    assert(meltedUnder.thickness_m == 0.0f);
    assert(iceCold.activeChunkCount() > 0);
    for (const auto& c : iceCold.chunks()) {
        if (c.active) {
            assert(c.base_scale[1] <= 0.12f);
            assert(c.base_scale[0] >= 0.35f && c.base_scale[2] >= 0.35f);
        }
    }
    assert(meltPos[1] < lagoon.water_level_y - 0.05f);

    // Chunks melt away under +20 C
    for (int i = 0; i < 120; ++i) {
        iceCold.update(20.0f, 0.1f);
    }
    assert(iceCold.activeChunkCount() == 0);

    // 5. Vehicle freeze-in: enter unfrozen lagoon water (>0 C), drop temperature to -30 C
    //    until ice encases submerged wheels/hull (ice_entrapment -> 1.0f), immobilizing it
    //    even under full throttle; raising temperature above 0 C thaws and frees it.
    iceCold.reset();
    world->setHandBrakeTarget(0.0f);
    world->setDriveTarget(0.0f);
    vCfg.chassis.initial_position = {deepX, terrain->sampleHeight(deepX, deepZ) + 0.05f, deepZ};
    assert(world->createSuspendedVehicle(vCfg, err));
    world->setPaused(false);
    world->setLagoonIceSystem(&iceCold);
    for (int i = 0; i < 60; ++i) {
        iceCold.update(10.0f, 1.0f / 60.0f);
        assert(world->stepFixed(1.0f / 60.0f));
    }
    assert(world->iceEntrapment() == 0.0f);

    // Freeze at -30 C around the submerged vehicle
    for (int i = 0; i < 80; ++i) {
        iceCold.update(-30.0f, 0.1f);
        assert(world->stepFixed(1.0f / 60.0f));
    }
    assert(world->iceEntrapment() >= 0.95f);

    const auto frozenInPos = world->chassisPosition();
    const auto preThrottleVt = world->vehicleTelemetry();
    const float lockedSteerFL = preThrottleVt.wheels[0].steer_angle_deg;
    const float lockedSteerFR = preThrottleVt.wheels[1].steer_angle_deg;
    world->setDriveTarget(1.0f);
    world->setSteeringTarget(1.0f);
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
        const auto stepVt = world->vehicleTelemetry();
        for (std::size_t w = 0; w < 4; ++w) {
            assert(stepVt.wheels[w].frozen_in_ice);
            assert(std::abs(stepVt.wheels[w].angular_velocity_rad_s) < 1.0e-3f);
        }
        assert(std::abs(stepVt.wheels[0].steer_angle_deg - lockedSteerFL) < 1.0e-3f);
        assert(std::abs(stepVt.wheels[1].steer_angle_deg - lockedSteerFR) < 1.0e-3f);
        assert(stepVt.engine_rpm < 1500.0f);
    }
    const auto lockedVt = world->vehicleTelemetry();
    assert(lockedVt.current_gear != 0);
    assert(lockedVt.engine_rpm > 900.0f && lockedVt.engine_rpm < 1500.0f);
    const auto stuckPos = world->chassisPosition();
    const float stuckDisp = std::hypot(stuckPos[0] - frozenInPos[0], stuckPos[2] - frozenInPos[2]);
    assert(stuckDisp < 0.05f);

    // Thaw at +20 C: ice melts and vehicle moves, spins wheels, and steers freely under throttle
    for (int i = 0; i < 150; ++i) {
        iceCold.update(20.0f, 0.1f);
        assert(world->stepFixed(1.0f / 60.0f));
    }
    assert(world->iceEntrapment() == 0.0f);
    const auto freedVt = world->vehicleTelemetry();
    float maxFreeWheelOmega = 0.0f;
    for (std::size_t w = 0; w < 4; ++w) {
        assert(!freedVt.wheels[w].frozen_in_ice);
        maxFreeWheelOmega = std::max(maxFreeWheelOmega, std::abs(freedVt.wheels[w].angular_velocity_rad_s));
    }
    assert(maxFreeWheelOmega > 0.5f);
    assert(std::abs(freedVt.wheels[0].steer_angle_deg - lockedSteerFL) > 5.0f);
    const auto freedPos = world->chassisPosition();
    const float freedDisp = std::hypot(freedPos[0] - frozenInPos[0], freedPos[2] - frozenInPos[2]);
    assert(freedDisp > 0.30f);

    // Reset clears all ice state
    iceCold.reset();
    assert(iceCold.sampleAt(deepX, deepZ).thickness_m == 0.0f);
    assert(iceCold.sampleAt(deepX, deepZ).intact_mask == 0.0f);
    assert(iceCold.activeChunkCount() == 0);

    return 0;
}
