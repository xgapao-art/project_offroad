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
    world->setFourWheelDrive(true);
    world->setDiffLocks(true);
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
    world->setFourWheelDrive(true);
    world->setDiffLocks(true);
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
    world->setFourWheelDrive(true);
    world->setDiffLocks(true);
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

    // 6. Temperature-dependent equilibrium cap:
    //    - Holding -1.9 C for 120 s caps thickness at ~3.2 cm (< 4.0 cm) and never becomes load-bearing.
    //    - Holding -30.0 C reaches max_thickness_m (0.25 m, load-bearing for 1900 kg).
    //    - Warming from -30.0 C to -1.9 C thins existing ice back down toward ~3.2 cm.
    LagoonIceSystem iceEq;
    iceEq.configure(lagoon, &(*terrain));
    assert(iceEq.targetThicknessForTemperature(5.0f) == 0.0f);
    assert(iceEq.targetThicknessForTemperature(0.0f) == 0.0f);
    assert(std::abs(iceEq.targetThicknessForTemperature(-1.9f) - 0.0323f) < 1.0e-4f);
    assert(std::abs(iceEq.targetThicknessForTemperature(-30.0f) - 0.51f) < 1.0e-4f);
    assert(std::abs(iceEq.targetThicknessForTemperature(-60.0f) - iceEq.config().max_thickness_m) < 1.0e-4f);

    for (int i = 0; i < 1200; ++i) { // 120 s at -1.9 C
        iceEq.update(-1.9f, 0.1f);
    }
    const float mildEqH = iceEq.sampleAt(deepX, deepZ).thickness_m;
    assert(mildEqH > 0.025f && mildEqH < 0.040f);
    assert(!iceEq.sampleAt(deepX, deepZ).supportsLoadKg(1900.0f));
    iceEq.clearGpuDirty();
    iceEq.update(-1.9f, 0.1f);
    assert(!iceEq.gpuDirty());

    for (int i = 0; i < 900; ++i) { // 90 s at -30 C reaches equilibrium (~0.51 m, supports MT-LB & K-700)
        iceEq.update(-30.0f, 0.1f);
    }
    const float deepEqH = iceEq.sampleAt(deepX, deepZ).thickness_m;
    assert(std::abs(deepEqH - iceEq.targetThicknessForTemperature(-30.0f)) < 1.0e-2f);
    assert(iceEq.sampleAt(deepX, deepZ).supportsLoadKg(1900.0f));
    assert(iceEq.sampleAt(deepX, deepZ).supportsLoadKg(11900.0f));

    for (int i = 0; i < 600; ++i) { // 60 s warming at -1.9 C thins back down toward ~3.2 cm
        iceEq.update(-1.9f, 0.1f);
    }
    const float warmedEqH = iceEq.sampleAt(deepX, deepZ).thickness_m;
    assert(warmedEqH > 0.025f && warmedEqH < 0.040f);
    assert(!iceEq.sampleAt(deepX, deepZ).supportsLoadKg(1900.0f));

    // 7. Floating IceChunk slabs bob vertically, pitch/roll with waves, drift gently,
    //    damp smoothly as the wake refreezes, and melt away above 0 C.
    LagoonIceSystem iceWave;
    iceWave.configure(lagoon, &(*terrain));
    iceWave.setUniformThickness(0.05f);
    assert(iceWave.fractureDisc(deepX, deepZ, 1.4f, 0.0f, -1.0f, 3.0f, 1900.0f));
    assert(iceWave.activeChunkCount() > 0);
    iceWave.recordWaveImpulse(deepX, deepZ, 0.045f, 1.95f, 3.2f);

    WindState waveWind{};
    waveWind.direction_xz = {0.84f, -0.54f};
    waveWind.effective_speed_mps = 3.0f;

    float minChunkY = 100.0f;
    float maxChunkY = -100.0f;
    float minPitch = 100.0f;
    float maxPitch = -100.0f;
    for (int i = 0; i < 120; ++i) {
        iceWave.update(0.0f, 1.0f / 60.0f, waveWind);
        for (const auto& c : iceWave.chunks()) {
            if (!c.active) continue;
            minChunkY = std::min(minChunkY, c.pos[1]);
            maxChunkY = std::max(maxChunkY, c.pos[1]);
            minPitch = std::min(minPitch, c.rotation_rad[0]);
            maxPitch = std::max(maxPitch, c.rotation_rad[0]);
            const auto cs = iceWave.sampleAt(c.pos[0], c.pos[2]);
            assert(cs.in_domain);
            assert(c.pos[1] >= lagoon.water_level_y - 0.15f && c.pos[1] <= lagoon.water_level_y + 0.15f);
        }
    }
    assert((maxChunkY - minChunkY) > 0.005f);
    assert((maxPitch - minPitch) > 0.01f);

    // Refreeze wake at -25 C: as intact_mask rises toward 1.0, chunk vertical velocity damps down
    float maxEarlyVy = 0.0f;
    float maxLateVy = 0.0f;
    for (int i = 0; i < 60; ++i) {
        iceWave.update(-25.0f, 0.1f, waveWind);
        for (const auto& c : iceWave.chunks()) {
            if (!c.active) continue;
            const auto cs = iceWave.sampleAt(c.pos[0], c.pos[2]);
            if (cs.intact_mask < 0.3f) {
                maxEarlyVy = std::max(maxEarlyVy, std::abs(c.vel[1]));
            } else if (cs.intact_mask > 0.70f) {
                maxLateVy = std::max(maxLateVy, std::abs(c.vel[1]));
            }
        }
    }
    assert(maxLateVy <= maxEarlyVy + 1.0e-3f);

    // Above 0 C chunks still melt away completely
    LagoonIceSystem iceMeltChunks;
    iceMeltChunks.configure(lagoon, &(*terrain));
    iceMeltChunks.setUniformThickness(0.05f);
    assert(iceMeltChunks.fractureDisc(deepX, deepZ, 1.4f, 0.0f, -1.0f, 3.0f, 1900.0f));
    assert(iceMeltChunks.activeChunkCount() > 0);
    for (int i = 0; i < 120; ++i) {
        iceMeltChunks.update(20.0f, 0.1f, waveWind);
    }
    assert(iceMeltChunks.activeChunkCount() == 0);

    // 8. Regression: rear wheels frozen in lagoon ice while front wheels sit on dry land
    //    must NOT lock front steering.
    float shoreX = lagoon.center_x;
    float shoreZ = lagoon.center_z;
    bool foundShore = false;
    for (int i = 0; i < 400; ++i) {
        const float z = lagoon.center_z - static_cast<float>(i) * 0.1f;
        const float frontH = terrain->sampleHeight(shoreX, z - 1.18f);
        const float rearH = terrain->sampleHeight(shoreX, z + 1.18f);
        if (frontH > lagoon.water_level_y + 0.15f && rearH < lagoon.water_level_y - 0.10f) {
            shoreZ = z;
            foundShore = true;
            break;
        }
    }
    assert(foundShore);

    iceCold.reset();
    world->setHandBrakeTarget(1.0f);
    world->setDriveTarget(0.0f);
    world->setSteeringTarget(0.0f);
    vCfg.chassis.initial_position = {shoreX, terrain->sampleHeight(shoreX, shoreZ) + 0.15f, shoreZ};
    assert(world->createSuspendedVehicle(vCfg, err));
    world->setFourWheelDrive(true);
    world->setDiffLocks(true);
    world->setPaused(false);
    world->setLagoonIceSystem(&iceCold);
    for (int i = 0; i < 60; ++i) {
        iceCold.update(10.0f, 1.0f / 60.0f);
        assert(world->stepFixed(1.0f / 60.0f));
    }
    for (int i = 0; i < 140; ++i) {
        iceCold.update(-30.0f, 0.1f);
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto rearFrozenVt = world->vehicleTelemetry();
    assert(!rearFrozenVt.wheels[0].frozen_in_ice);
    assert(!rearFrozenVt.wheels[1].frozen_in_ice);
    assert(rearFrozenVt.wheels[2].frozen_in_ice);
    assert(rearFrozenVt.wheels[3].frozen_in_ice);

    world->setSteeringTarget(1.0f);
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto steerFreeVt = world->vehicleTelemetry();
    assert(std::abs(steerFreeVt.wheels[0].steer_angle_deg) > 5.0f);
    assert(std::abs(steerFreeVt.wheels[1].steer_angle_deg) > 5.0f);

    // 9. Smooth deceleration: moving vehicle (~11 km/h) entering freezing lagoon water
    //    decelerates gradually over multiple steps (no single-frame >50% velocity drop)
    //    before settling and locking its submerged wheels.
    float southShoreZ = lagoon.center_z;
    bool foundSouthShore = false;
    for (int i = 0; i < 400; ++i) {
        const float z = lagoon.center_z + static_cast<float>(i) * 0.1f;
        if (terrain->sampleHeight(shoreX, z) > lagoon.water_level_y + 0.05f) {
            southShoreZ = z;
            foundSouthShore = true;
            break;
        }
    }
    assert(foundSouthShore);

    iceCold.reset();
    const float entryZ = southShoreZ + 4.5f;
    vCfg.chassis.initial_position = {shoreX, terrain->sampleHeight(shoreX, entryZ) + 0.65f, entryZ};
    assert(world->createSuspendedVehicle(vCfg, err));
    world->setFourWheelDrive(true);
    world->setDiffLocks(true);
    world->setPaused(false);
    world->setLagoonIceSystem(&iceCold);
    world->setHandBrakeTarget(0.0f);
    world->setSteeringTarget(0.0f);
    world->setDriveTarget(1.0f);
    float prevSpeed = 0.0f;
    for (int i = 0; i < 300; ++i) {
        iceCold.update(10.0f, 1.0f / 60.0f);
        assert(world->stepFixed(1.0f / 60.0f));
        const auto v = world->chassisLinearVelocity();
        prevSpeed = std::hypot(v[0], v[2]);
        if (world->chassisPosition()[2] < southShoreZ - 2.0f && prevSpeed > 2.5f) {
            break;
        }
    }
    assert(world->chassisPosition()[2] < southShoreZ - 1.5f);
    assert(prevSpeed > 2.5f);

    world->setDriveTarget(0.0f);
    int stepsAboveHalfMps = 0;
    bool settledAndLocked = false;
    for (int i = 0; i < 360; ++i) {
        iceCold.update(-30.0f, 0.05f);
        assert(world->stepFixed(1.0f / 60.0f));
        const auto v = world->chassisLinearVelocity();
        const float curSpeed = std::hypot(v[0], v[2]);
        if (prevSpeed > 0.60f) {
            assert(curSpeed >= prevSpeed * 0.50f);
        }
        if (curSpeed > 0.50f) {
            ++stepsAboveHalfMps;
        }
        const auto vtNow = world->vehicleTelemetry();
        if (curSpeed < 0.05f && vtNow.wheels[0].frozen_in_ice && vtNow.wheels[1].frozen_in_ice &&
            vtNow.wheels[2].frozen_in_ice && vtNow.wheels[3].frozen_in_ice) {
            settledAndLocked = true;
            break;
        }
        prevSpeed = curSpeed;
    }
    assert(stepsAboveHalfMps >= 15);
    assert(settledAndLocked);

    // 10. Regression: moving submerged vehicle at -6 C keeps fracturing intact thin ice
    //     ahead of its front bumper and hull rather than clipping through unbroken white ice.
    iceCold.reset();
    for (int i = 0; i < 600; ++i) {
        iceCold.update(-6.0f, 0.1f);
    }
    const float testMidZ = southShoreZ - 5.0f;
    const auto preBreakSample = iceCold.sampleAt(shoreX, testMidZ);
    assert(preBreakSample.in_domain);
    assert(preBreakSample.thickness_m > 0.05f);
    assert(preBreakSample.intact_mask > 0.95f);
    assert(!preBreakSample.supportsLoadKg(1900.0f));

    vCfg.chassis.initial_position = {shoreX, terrain->sampleHeight(shoreX, entryZ) + 0.65f, entryZ};
    assert(world->createSuspendedVehicle(vCfg, err));
    world->setFourWheelDrive(true);
    world->setDiffLocks(true);
    world->setPaused(false);
    world->setLagoonIceSystem(&iceCold);
    world->setHandBrakeTarget(0.0f);
    world->setSteeringTarget(0.0f);
    world->setDriveTarget(1.0f);

    bool movedDeepIntoSubmergedIce = false;
    for (int i = 0; i < 360; ++i) {
        iceCold.update(-6.0f, 1.0f / 60.0f);
        assert(world->stepFixed(1.0f / 60.0f));
        const auto pos = world->chassisPosition();
        const auto vel = world->chassisLinearVelocity();
        const float spd = std::hypot(vel[0], vel[2]);
        if (pos[2] < southShoreZ - 6.0f && spd > 0.5f) {
            movedDeepIntoSubmergedIce = true;
            break;
        }
    }
    assert(movedDeepIntoSubmergedIce);
    const auto movingFinalPos = world->chassisPosition();
    const auto hullIce = iceCold.sampleAt(movingFinalPos[0], movingFinalPos[2]);
    const auto bumperIce = iceCold.sampleAt(movingFinalPos[0], movingFinalPos[2] - 1.95f);
    const auto midChannelIce = iceCold.sampleAt(shoreX, 0.5f * (southShoreZ + movingFinalPos[2]));
    assert(hullIce.in_domain && hullIce.intact_mask == 0.0f);
    assert(bumperIce.in_domain && bumperIce.intact_mask == 0.0f);
    assert(midChannelIce.in_domain && midChannelIce.intact_mask == 0.0f);
    assert(iceCold.activeChunkCount() > 0);

    // Reset clears all ice state
    iceCold.reset();
    assert(iceCold.sampleAt(deepX, deepZ).thickness_m == 0.0f);
    assert(iceCold.sampleAt(deepX, deepZ).intact_mask == 0.0f);
    assert(iceCold.activeChunkCount() == 0);
    assert(!iceCold.hasAnyIce());
    assert(!iceCold.hasFracturedOpenWater());

    // 10. Warm-weather fast-path & analytical wave gradient accuracy
    LagoonIceSystem iceFastPath;
    iceFastPath.configure(lagoon, &(*terrain));
    assert(!iceFastPath.hasAnyIce());
    for (int i = 0; i < 10; ++i) {
        iceFastPath.update(12.0f, 0.1f, waveWind);
    }
    assert(!iceFastPath.hasAnyIce());
    assert(!iceFastPath.hasFracturedOpenWater());
    assert(iceFastPath.diagnostics().max_thickness_m == 0.0f);

    // Analytical gradient matches central finite differences in open deep water (wind + ring impulse)
    iceFastPath.recordWaveImpulse(deepX - 1.5f, deepZ + 0.8f, 0.045f, 1.95f, 3.2f);
    iceFastPath.update(12.0f, 0.1f, waveWind, 1.25f);
    const float evalT = 1.85f;
    const auto wCenter = iceFastPath.sampleWaveSurface(deepX, deepZ, evalT, waveWind);
    constexpr float kFdEps = 1.0e-3f;
    const float fdGx =
        (iceFastPath.sampleWaveSurface(deepX + kFdEps, deepZ, evalT, waveWind).height_offset_m -
         iceFastPath.sampleWaveSurface(deepX - kFdEps, deepZ, evalT, waveWind).height_offset_m) /
        (2.0f * kFdEps);
    const float fdGz =
        (iceFastPath.sampleWaveSurface(deepX, deepZ + kFdEps, evalT, waveWind).height_offset_m -
         iceFastPath.sampleWaveSurface(deepX, deepZ - kFdEps, evalT, waveWind).height_offset_m) /
        (2.0f * kFdEps);
    assert(std::abs(wCenter.grad_x - fdGx) < 5.0e-3f);
    assert(std::abs(wCenter.grad_z - fdGz) < 5.0e-3f);

    // Freeze, fracture, and melt back to warm fast-path
    iceFastPath.update(-20.0f, 0.1f, waveWind);
    assert(iceFastPath.hasAnyIce());
    iceFastPath.setUniformThickness(0.06f);
    assert(iceFastPath.hasAnyIce());
    assert(!iceFastPath.hasFracturedOpenWater());
    assert(iceFastPath.fractureDisc(deepX, deepZ, 1.2f, 0.0f, -1.0f, 2.0f, 1900.0f));
    assert(iceFastPath.hasFracturedOpenWater());

    // Floating ice chunks keep readable 3D thickness and positive freeboard above waterline
    // even as current_scale_factor shrinks during their lifetime.
    WindState calmWind{};
    calmWind.effective_speed_mps = 0.0f;
    for (int step = 0; step < 30; ++step) {
        iceFastPath.update(-5.0f, 0.05f, calmWind);
    }
    bool checkedFloatingChunk = false;
    for (const auto& c : iceFastPath.chunks()) {
        if (!c.active || c.current_scale_factor < 0.25f) {
            continue;
        }
        assert(c.base_scale[1] >= 0.055f);
        const float topY = c.pos[1] + 0.5f * c.base_scale[1] * c.current_scale_factor;
        assert(topY > lagoon.water_level_y);
        checkedFloatingChunk = true;
    }
    assert(checkedFloatingChunk);

    for (int i = 0; i < 60; ++i) {
        iceFastPath.update(25.0f, 0.1f, waveWind);
    }
    assert(!iceFastPath.hasAnyIce());
    assert(!iceFastPath.hasFracturedOpenWater());

    // Authoritative water-presence check: dry depressions below y=0 or pond level
    // outside active water bounds (or with zero water depth) must NEVER report water.
    {
        const float outX = lagoon.center_x + lagoon.world_size_x + 25.0f;
        const float outZ = lagoon.center_z + lagoon.world_size_z + 25.0f;
        const IceSample outsideSample = iceFastPath.sampleAt(outX, outZ);
        if (outsideSample.in_domain || outsideSample.hasWaterAtPoint(lagoon.water_level_y, -2.5f)) {
            std::cerr << "FAIL: dry point below water_level_y outside lagoon bounds reported water\n";
            return 1;
        }

        IceSample dryBankSample{};
        dryBankSample.in_domain = true;
        dryBankSample.water_depth_m = 0.0f;
        if (dryBankSample.hasWaterAtPoint(lagoon.water_level_y, lagoon.water_level_y - 0.5f)) {
            std::cerr << "FAIL: dry bank cell with water_depth_m == 0 reported water\n";
            return 1;
        }

        const IceSample insideWaterSample = iceFastPath.sampleAt(deepX, deepZ);
        if (!insideWaterSample.in_domain || insideWaterSample.water_depth_m <= 0.0f ||
            !insideWaterSample.hasWaterAtPoint(lagoon.water_level_y, lagoon.water_level_y - 0.15f)) {
            std::cerr << "FAIL: point inside active lagoon with depth > 0 did not report water\n";
            return 1;
        }
        if (insideWaterSample.hasWaterAtPoint(lagoon.water_level_y, lagoon.water_level_y + 0.50f)) {
            std::cerr << "FAIL: point high above water surface reported water\n";
            return 1;
        }
    }

    return 0;
}
