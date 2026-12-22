#include "physics/PhysicsWorld.hpp"
#include "world/DirtClodSystem.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/SurfaceMaterial.hpp"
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

    // Locate deep lagoon water point and dry flat land point
    float waterX = lagoon.center_x;
    float waterZ = lagoon.center_z;
    for (int iz = 0; iz < 32; ++iz) {
        const float z = lagoon.world_min_z + (static_cast<float>(iz) + 0.5f) * (lagoon.world_size_z / 32.0f);
        for (int ix = 0; ix < 32; ++ix) {
            const float x = lagoon.world_min_x + (static_cast<float>(ix) + 0.5f) * (lagoon.world_size_x / 32.0f);
            if (lagoon.water_level_y - terrain->sampleHeight(x, z) > 0.35f) {
                waterX = x;
                waterZ = z;
                break;
            }
        }
    }
    const float dryX = 8.0f;
    const float dryZ = 8.0f;
    assert(terrain->sampleHeight(dryX, dryZ) > lagoon.water_level_y + 0.05f);

    // 1. Thermodynamic accumulation below 0 C, melting above 0 C, open water suppression vs intact ice
    {
        LagoonIceSystem ice;
        ice.configure(lagoon, &(*terrain));

        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), &ice);
        assert(snow.depthMeters() == 0.0f);

        // Snowing at -8 C (dry powder) accumulates smoothly
        for (int i = 0; i < 120; ++i) {
            snow.update(-8.0f, 1.0f, 0.0f, 0.05f); // 6s total -> ~7.2 cm
        }
        assert(snow.depthMeters() > 0.06f && snow.depthMeters() < 0.09f);
        assert(snow.wetness() < 0.05f); // Dry powder well below -4 C

        // Unfrozen open lagoon water retains zero snow, while dry land and low dry ditches outside the lagoon get full depth
        const auto dryS = snow.sampleAt(dryX, dryZ);
        const auto ditchS = snow.sampleAt(-30.0f, 60.0f);
        assert(terrain->sampleHeight(-30.0f, 60.0f) < lagoon.water_level_y - 0.5f);
        const auto openWaterS = snow.sampleAt(waterX, waterZ);
        assert(!dryS.on_open_water && dryS.effective_depth_m > 0.06f);
        assert(!ditchS.on_open_water && ditchS.effective_depth_m > 0.06f);
        assert(openWaterS.on_open_water && openWaterS.effective_depth_m == 0.0f);

        // Freeze lagoon ice (10 cm -> 800 kg capacity) -> snow sits on top of intact ice,
        // then fracturing under 1900 kg creates open water where snow clears immediately
        ice.setUniformThickness(0.10f);
        const auto frozenIceS = snow.sampleAt(waterX, waterZ);
        assert(!frozenIceS.on_open_water && frozenIceS.on_ice && frozenIceS.effective_depth_m > 0.06f);

        // Fracture a wake hole in the ice -> open water clears snow there immediately
        const bool broke = ice.fractureDisc(waterX, waterZ, 1.2f, 0.0f, -1.0f, 2.0f, 1900.0f);
        assert(broke);
        const auto wakeS = snow.sampleAt(waterX, waterZ);
        assert(wakeS.on_open_water && wakeS.effective_depth_m == 0.0f);

        // Warming to -0.5 C with light snowfall yields denser wet snow
        for (int i = 0; i < 60; ++i) {
            snow.update(-0.5f, 0.6f, 0.0f, 0.05f);
        }
        assert(snow.wetness() > 0.25f);

        // Above 0 C melts snow progressively; rain accelerates melting
        const float beforeMelt = snow.depthMeters();
        for (int i = 0; i < 40; ++i) {
            snow.update(5.0f, 0.0f, 0.0f, 0.05f); // 2s dry melt
        }
        const float dryMelted = beforeMelt - snow.depthMeters();
        assert(dryMelted > 0.01f);

        const float beforeRainMelt = snow.depthMeters();
        for (int i = 0; i < 40; ++i) {
            snow.update(5.0f, 0.0f, 1.0f, 0.05f); // 2s rainy melt
        }
        const float rainMelted = beforeRainMelt - snow.depthMeters();
        assert(rainMelted > dryMelted * 1.5f || snow.depthMeters() == 0.0f);
    }

    // 2. carveWheelRut() clearing & compaction + GPU dirty batching
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(0.14f, 0.1f);
        snow.clearGpuDirty();

        const auto untouched = snow.sampleAt(dryX, dryZ);
        assert(std::abs(untouched.effective_depth_m - 0.14f) < 1.0e-4f);
        assert(untouched.compacted_ratio == 0.0f);

        for (int s = 0; s < 10; ++s) {
            snow.carveWheelRut(dryX, dryZ + static_cast<float>(s) * 0.18f, 0.389f, 0.26f, 475.0f);
        }
        assert(snow.gpuDirty());
        snow.update(-6.0f, 0.0f, 0.0f, 0.016f);
        const auto rect = snow.gpuDirtyRect();
        assert(!rect.empty() && rect.width < 16u && rect.height < 24u);
        std::vector<std::uint8_t> dirtyBytes;
        snow.copyGpuDirtyRectBytes(dirtyBytes);
        assert(dirtyBytes.size() == static_cast<std::size_t>(rect.width) * rect.height * 4u);
        const auto& bytes = snow.gpuBytes();
        assert(bytes.size() == static_cast<std::size_t>(snow.config().resolution) * snow.config().resolution * 4u);
        snow.clearGpuDirty();
        assert(!snow.gpuDirty() && snow.gpuDirtyRect().empty());

        const auto rutted = snow.sampleAt(dryX, dryZ + 0.54f);
        assert(rutted.effective_depth_m < untouched.effective_depth_m * 0.45f);
        assert(rutted.cleared_factor > 0.55f);
        assert(rutted.compacted_ratio > 0.60f);
    }

    // 3. sampleGroundSurfaceAt() snow debris blending & rut fallback
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(0.06f, 0.0f);

        const SurfaceMaterialSample bareSoil = sampleGroundSurfaceAt(dryX, dryZ, &(*terrain), false, nullptr, nullptr);
        const SurfaceMaterialSample snowCovered = sampleGroundSurfaceAt(dryX, dryZ, &(*terrain), false, nullptr, &snow);
        // Bright cold powder lifts albedo toward off-white and increases air_drag
        assert(snowCovered.base_color[0] > 0.85f && snowCovered.base_color[2] > 0.88f);
        assert(snowCovered.air_drag > bareSoil.air_drag + 1.0f);
        assert(snowCovered.bounce < bareSoil.bounce);

        // Deeply cleared rut exposes more underlying soil (lower albedo & drag than virgin snow)
        snow.carveWheelRut(dryX, dryZ, 0.389f, 0.28f, 600.0f);
        const SurfaceMaterialSample insideRut = sampleGroundSurfaceAt(dryX, dryZ, &(*terrain), false, nullptr, &snow);
        assert(insideRut.base_color[0] < snowCovered.base_color[0] - 0.12f);
        assert(insideRut.air_drag < snowCovered.air_drag - 0.25f);
    }

    // 4. PhysicsWorld snow drag / grip & wheel rut carving response
    {
        auto runDriveScenario = [&](float snowDepthM, float snowWetness, SnowAccumulationSystem* snowPtr) -> float {
            PhysicsConfig pCfg{};
            pCfg.start_paused = false;
            auto pwOpt = PhysicsWorld::create(pCfg, err);
            assert(pwOpt.has_value());
            PhysicsWorld& pw = *pwOpt;

            assert(pw.createTerrainCollider(*terrain, err));

            VehicleSuspensionConfig vCfg{};
            vCfg.chassis.initial_position = {6.0f, terrain->sampleHeight(6.0f, 4.0f) + 0.08f, 4.0f};
            assert(pw.createSuspendedVehicle(vCfg, err));
            if (snowPtr) {
                snowPtr->configure(&(*terrain), nullptr);
                snowPtr->setUniformDepthForTest(snowDepthM, snowWetness);
                pw.setSnowAccumulationSystem(snowPtr);
            }

            pw.setDriveTarget(1.0f);
            for (int i = 0; i < 180; ++i) { // 3.0 seconds
                assert(pw.stepFixed(1.0f / 60.0f));
            }
            return pw.vehicleTelemetry().chassis_speed_mps;
        };

        const float drySpeed = runDriveScenario(0.0f, 0.0f, nullptr);
        SnowAccumulationSystem deepSnow;
        const float deepWetSnowSpeed = runDriveScenario(0.26f, 0.85f, &deepSnow);

        assert(drySpeed > 4.0f);
        assert(deepWetSnowSpeed > 0.4f); // Keeps moving smoothly without abrupt dead stop
        assert(deepWetSnowSpeed < drySpeed * 0.88f); // Deep wet snow imposes noticeable plowing drag & slip
        // Driving across snow must have carved persistent ruts behind the vehicle
        const auto startSample = deepSnow.sampleAt(5.24f, 2.82f);
        const auto midPathSample = deepSnow.sampleAt(5.24f, 1.50f);
        assert(startSample.compacted_ratio > 0.1f || midPathSample.compacted_ratio > 0.1f ||
               startSample.cleared_factor > 0.1f || midPathSample.cleared_factor > 0.1f);
    }

    // 5. Stationary vehicle stability on 0.40 m deep snow (zero vertical jitter / rut flip-flopping)
    {
        PhysicsConfig pCfg{};
        pCfg.start_paused = false;
        auto pwOpt = PhysicsWorld::create(pCfg, err);
        assert(pwOpt.has_value());
        PhysicsWorld& pw = *pwOpt;
        assert(pw.createTerrainCollider(*terrain, err));

        VehicleSuspensionConfig vCfg{};
        vCfg.chassis.initial_position = {6.0f, terrain->sampleHeight(6.0f, 4.0f) + 0.08f, 4.0f};
        assert(pw.createSuspendedVehicle(vCfg, err));

        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(0.40f, 0.25f);
        pw.setSnowAccumulationSystem(&snow);
        pw.setHandBrakeTarget(1.0f);

        for (int i = 0; i < 120; ++i) { // 2.0 s settle
            assert(pw.stepFixed(1.0f / 60.0f));
        }
        snow.clearGpuDirty();

        float maxAbsVy = 0.0f;
        for (int i = 0; i < 120; ++i) { // 2.0 s stationary observation
            assert(pw.stepFixed(1.0f / 60.0f));
            const auto vt = pw.vehicleTelemetry();
            maxAbsVy = std::max(maxAbsVy, std::abs(vt.chassis_vertical_velocity_mps));
            for (std::size_t wi = 0; wi < 4; ++wi) {
                assert(vt.wheels[wi].has_contact);
                assert(vt.wheels[wi].snow_depth_m > 0.35f);
                assert(vt.wheels[wi].wheel_sinkage_m < 0.005f);
            }
        }
        assert(maxAbsVy < 0.03f);
        assert(!snow.gpuDirty());
    }

    // 6. Temperature + intensity equilibrium caps, dry preservation, sub-zero settling
    {
        assert(std::abs(SnowAccumulationSystem::computeSnowEquilibriumCapMeters(0.0f, 1.0f) - 0.0f) < 1e-5f);
        assert(std::abs(SnowAccumulationSystem::computeSnowEquilibriumCapMeters(-1.0f, 1.0f) - 0.106f) < 1e-4f);
        assert(std::abs(SnowAccumulationSystem::computeSnowEquilibriumCapMeters(-5.0f, 1.0f) - 0.370f) < 1e-4f);
        assert(std::abs(SnowAccumulationSystem::computeSnowEquilibriumCapMeters(-10.0f, 1.0f) - 0.700f) < 1e-4f);
        assert(std::abs(SnowAccumulationSystem::computeSnowEquilibriumCapMeters(-20.0f, 1.0f) - 1.360f) < 1e-4f);
        assert(std::abs(SnowAccumulationSystem::computeSnowEquilibriumCapMeters(-30.0f, 1.0f) - 2.000f) < 1e-4f);

        SnowAccumulationSystem snowMild;
        for (int i = 0; i < 600; ++i) {
            snowMild.update(-1.0f, 1.0f, 0.0f, 0.10f);
        }
        assert(std::abs(snowMild.depthMeters() - 0.106f) < 0.002f);
        assert(std::abs(snowMild.equilibriumCapMeters() - 0.106f) < 1e-4f);

        SnowAccumulationSystem snowFive;
        for (int i = 0; i < 600; ++i) {
            snowFive.update(-5.0f, 1.0f, 0.0f, 0.10f);
        }
        assert(std::abs(snowFive.depthMeters() - 0.370f) < 0.002f);

        SnowAccumulationSystem snowArctic;
        for (int i = 0; i < 2000; ++i) {
            snowArctic.update(-30.0f, 1.0f, 0.0f, 0.10f);
        }
        assert(std::abs(snowArctic.depthMeters() - 2.000f) < 0.002f);

        SnowAccumulationSystem snowLight;
        for (int i = 0; i < 2000; ++i) {
            snowLight.update(-20.0f, 0.25f, 0.0f, 0.10f);
        }
        const float expectedLightCap = SnowAccumulationSystem::computeSnowEquilibriumCapMeters(-20.0f, 0.25f);
        assert(std::abs(expectedLightCap - 0.340f) < 1e-4f);
        assert(std::abs(snowLight.depthMeters() - expectedLightCap) < 0.003f);

        snowLight.update(-10.0f, 0.0f, 0.0f, 0.10f);
        const float preservedBefore = snowLight.depthMeters();
        for (int i = 0; i < 300; ++i) {
            snowLight.update(-10.0f, 0.0f, 0.0f, 0.10f);
        }
        assert(std::abs(snowLight.depthMeters() - preservedBefore) < 1e-5f);

        SnowAccumulationSystem snowSettle;
        snowSettle.setUniformDepthForTest(1.50f, 0.0f);
        snowSettle.update(-1.0f, 1.0f, 0.0f, 0.10f);
        assert(snowSettle.depthMeters() < 1.50f && snowSettle.depthMeters() > 1.40f);
        for (int i = 0; i < 800; ++i) {
            snowSettle.update(-1.0f, 1.0f, 0.0f, 0.10f);
        }
        assert(std::abs(snowSettle.depthMeters() - 0.106f) < 0.003f);

        for (int i = 0; i < 200; ++i) {
            snowSettle.update(4.0f, 0.0f, 0.0f, 0.10f);
        }
        assert(snowSettle.depthMeters() == 0.0f);
    }

    // 7. No parked levitation when snow grows 0 -> 2.00 m + vehicle footprint snow shadow
    {
        PhysicsConfig pCfg{};
        pCfg.start_paused = false;
        auto pwOpt = PhysicsWorld::create(pCfg, err);
        assert(pwOpt.has_value());
        PhysicsWorld& pw = *pwOpt;
        assert(pw.createTerrainCollider(*terrain, err));

        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        const float bareGroundY = terrain->sampleHeight(6.0f, 4.0f);

        VehicleSuspensionConfig vCfg{};
        vCfg.chassis.initial_position = {6.0f, bareGroundY + 0.08f, 4.0f};
        assert(pw.createSuspendedVehicle(vCfg, err));
        pw.setSnowAccumulationSystem(&snow);
        pw.setHandBrakeTarget(1.0f);

        for (int i = 0; i < 120; ++i) {
            assert(pw.stepFixed(1.0f / 60.0f));
        }
        const float parkedY0 = pw.chassisPosition()[1];

        SnowVehicleFootprint fp{};
        fp.valid = true;
        fp.center_xz = {6.0f, 4.0f};
        fp.forward_xz = {0.0f, -1.0f};
        fp.right_xz = {1.0f, 0.0f};
        fp.half_width_m = 0.935f;
        fp.half_length_m = 2.02f;

        float maxAbsVy = 0.0f;
        for (int i = 0; i < 1800; ++i) { // Grow 0 -> ~2.00 m over 180 s
            snow.update(-30.0f, 1.0f, 0.0f, 0.10f, &fp);
            assert(pw.stepFixed(1.0f / 60.0f));
            maxAbsVy = std::max(maxAbsVy, std::abs(pw.vehicleTelemetry().chassis_vertical_velocity_mps));
        }
        assert(snow.depthMeters() > 1.90f);
        const float parkedYAfter = pw.chassisPosition()[1];
        assert(std::abs(parkedYAfter - parkedY0) < 0.05f); // Zero levitation!
        assert(maxAbsVy < 0.03f);

        const auto underFootprint = snow.sampleAt(6.0f, 4.0f);
        const auto outsideOpen = snow.sampleAt(6.0f + 4.0f, 4.0f);
        assert(underFootprint.shelter_factor > 0.70f);
        assert(underFootprint.effective_depth_m < outsideOpen.effective_depth_m * 0.25f);
    }

    // 8. Bumper snow plowing: clears swath, pushes bow wave berm ahead/sides, leaves mound when reversing away
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(0.50f, 0.0f);
        snow.clearGpuDirty();

        // Advance front bumper northward (-Z) from Z=10 to Z=6
        BumperPlowResult lastRes{};
        for (int step = 0; step < 25; ++step) {
            const float bz = 10.0f - static_cast<float>(step) * 0.16f;
            lastRes = snow.pushSnowBumper(8.0f, bz, 0.0f, -1.0f, 0.875f, 0.360f, 1.6f, false, 0.10f);
        }
        assert(lastRes.actively_plowing);
        assert(lastRes.pile_volume_m3 > 0.12f);
        assert(snow.gpuDirty());

        // Swath behind bumper (e.g. Z=8) is cleared across bumper width
        const auto swathMid = snow.sampleAt(8.0f, 8.0f);
        const auto swathOuter = snow.sampleAt(8.6f, 8.0f);
        assert(swathMid.cleared_factor > 0.25f);
        assert(swathOuter.cleared_factor > 0.15f);

        // Bow wave berm ahead of where bumper stopped (Z ~ 6.16 - 0.50 = 5.66) & side walls
        const auto aheadMound = snow.sampleAt(8.0f, 5.66f);
        const auto sideBerm = snow.sampleAt(8.0f + 1.24f, 6.20f);
        assert(aheadMound.berm_height_m > 0.12f);
        assert(sideBerm.berm_height_m > 0.04f);

        // Reversing away detaches pile while leaving pushed mound intact on ground
        snow.pushSnowBumper(8.0f, 6.80f, 0.0f, -1.0f, 0.875f, 0.360f, 1.2f, false, 0.10f);
        const auto moundAfterReverse = snow.sampleAt(8.0f, 5.66f);
        assert(moundAfterReverse.berm_height_m > 0.10f);
    }

    // 9. Flat-ground passability thresholds: ~0.45 m dry powder crawls vs 0.65/1.50 m dry & 0.42 m wet stall
    {
        auto driveThroughSnow = [&](float depthM, float wetness, float targetX, float targetZ) -> float {
            PhysicsConfig pCfg{};
            pCfg.start_paused = false;
            auto pwOpt = PhysicsWorld::create(pCfg, err);
            assert(pwOpt.has_value());
            PhysicsWorld& pw = *pwOpt;
            assert(pw.createTerrainCollider(*terrain, err));

            const float groundY = terrain->sampleHeight(targetX, targetZ);
            VehicleSuspensionConfig vCfg{};
            vCfg.chassis.initial_position = {targetX, groundY + 0.08f, targetZ};
            assert(pw.createSuspendedVehicle(vCfg, err));

            SnowAccumulationSystem snow;
            snow.configure(&(*terrain), nullptr);
            snow.setUniformDepthForTest(depthM, wetness);
            pw.setSnowAccumulationSystem(&snow);
            pw.setFourWheelDrive(true);
            pw.setLowRange(true);
            pw.setDriveTarget(1.0f);

            for (int i = 0; i < 240; ++i) { // 4.0 s
                assert(pw.stepFixed(1.0f / 60.0f));
            }
            const auto pos = pw.chassisPosition();
            return std::hypot(pos[0] - targetX, pos[2] - targetZ);
        };

        const float distDryPassable = driveThroughSnow(0.45f, 0.0f, 6.0f, 4.0f);
        const float distDryStallMid = driveThroughSnow(0.65f, 0.0f, 6.0f, 4.0f);
        const float distDryStallDeep = driveThroughSnow(1.50f, 0.0f, 6.0f, 4.0f);
        const float distWetStall = driveThroughSnow(0.42f, 1.0f, 6.0f, 4.0f);

        std::cout << "Snow passability travel (4s L1): 0.45m_dry=" << distDryPassable
                  << "m, 0.65m_dry=" << distDryStallMid
                  << "m, 1.50m_dry=" << distDryStallDeep
                  << "m, 0.42m_wet=" << distWetStall << "m\n";
        assert(distDryPassable > 2.0f);
        assert(distDryStallMid < distDryPassable * 0.45f);
        assert(distDryStallDeep < 0.8f);
        assert(distWetStall < distDryPassable * 0.45f);
    }

    // 10. Combined bumper plow + wheel ruts keep tire tracks deeply cleared & low-berm + exact R8G8B8A8 dirty-rect copy
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(0.50f, 0.0f);
        snow.clearGpuDirty();

        BumperPlowResult plowOut{};
        for (int step = 0; step < 25; ++step) {
            const float bz = 12.0f - static_cast<float>(step) * 0.16f;
            const float wheelZ = bz + 0.84f;
            plowOut = snow.pushSnowBumper(10.0f, bz, 0.0f, -1.0f, 0.875f, 0.360f, 1.6f, false, 0.10f);
            snow.carveWheelRut(10.0f - 0.76f, wheelZ, 0.389f, 0.26f, 475.0f);
            snow.carveWheelRut(10.0f + 0.76f, wheelZ, 0.389f, 0.26f, 475.0f);
        }
        assert(plowOut.actively_plowing);

        const auto leftRut = snow.sampleAt(10.0f - 0.76f, 10.0f);
        const auto rightRut = snow.sampleAt(10.0f + 0.76f, 10.0f);
        const auto centerSwath = snow.sampleAt(10.0f, 10.0f);
        const auto outerWall = snow.sampleAt(10.0f + 1.24f, 9.20f);
        const auto bowWave = snow.sampleAt(10.0f, 12.0f - 24.0f * 0.16f - 0.50f);

        assert(leftRut.cleared_factor > 0.65f && leftRut.compacted_ratio > 0.65f && leftRut.berm_height_m < 0.03f);
        assert(rightRut.cleared_factor > 0.65f && rightRut.compacted_ratio > 0.65f && rightRut.berm_height_m < 0.03f);
        assert(leftRut.cleared_factor > centerSwath.cleared_factor + 0.20f);
        assert(outerWall.berm_height_m > 0.04f);
        assert(bowWave.berm_height_m > 0.12f);

        // Verify 4-byte R8G8B8A8 dirty-rect packing matches gpuBytes() across every row & byte offset
        const auto rect = snow.gpuDirtyRect();
        assert(rect.x > 0u && rect.z > 0u && rect.width > 4u && rect.height > 4u);
        std::vector<std::uint8_t> dirtyBytes;
        snow.copyGpuDirtyRectBytes(dirtyBytes);
        const std::size_t rowBytes = static_cast<std::size_t>(rect.width) * 4u;
        assert(dirtyBytes.size() == rowBytes * static_cast<std::size_t>(rect.height));
        const std::size_t fullStride = static_cast<std::size_t>(snow.config().resolution) * 4u;
        const auto& fullBytes = snow.gpuBytes();
        for (std::uint32_t row = 0; row < rect.height; ++row) {
            const std::size_t fullRowOff =
                static_cast<std::size_t>(rect.z + row) * fullStride + static_cast<std::size_t>(rect.x) * 4u;
            const std::size_t dirtyRowOff = static_cast<std::size_t>(row) * rowBytes;
            for (std::size_t colByte = 0; colByte < rowBytes; ++colByte) {
                assert(dirtyBytes[dirtyRowOff + colByte] == fullBytes[fullRowOff + colByte]);
            }
        }
    }

    // 11. Curved & overlapping bumper passes satisfy angle-of-repose smoothness without wheel-rut spikes
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(0.55f, 0.0f);

        const float centerX = 14.0f;
        const float centerZ = 14.0f;
        const float turnRadius = 6.5f;
        const float dTheta = 0.025f; // ~0.16 m forward step along curve
        const int totalSteps = 180;  // 4.5 rad curved overlap
        for (int step = 0; step < totalSteps; ++step) {
            const float theta = static_cast<float>(step) * dTheta;
            const float dirX = -std::sin(theta);
            const float dirZ = std::cos(theta);
            const float rightX = std::cos(theta);
            const float rightZ = std::sin(theta);
            const float bx = centerX + rightX * turnRadius;
            const float bz = centerZ + rightZ * turnRadius;
            snow.pushSnowBumper(bx, bz, dirX, dirZ, 0.875f, 0.360f, 1.8f, false, 0.08f);

            const float wx = bx - dirX * 0.82f;
            const float wz = bz - dirZ * 0.82f;
            snow.carveWheelRut(wx - rightX * 0.76f, wz - rightZ * 0.76f, 0.389f, 0.26f, 475.0f);
            snow.carveWheelRut(wx + rightX * 0.76f, wz + rightZ * 0.76f, 0.389f, 0.26f, 475.0f);
        }

        const int res = static_cast<int>(snow.config().resolution);
        const float cellSize = snow.config().world_size_x / static_cast<float>(res);
        const float maxNeighborDelta = snow.config().max_repose_slope * cellSize + 0.045f;
        const float halfExtent = snow.config().world_size_x * 0.5f;

        float peakBermM = 0.0f;
        float maxObservedDeltaM = 0.0f;
        int checkedCells = 0;
        for (float wz = 5.0f; wz <= 23.0f; wz += cellSize) {
            for (float wx = 5.0f; wx <= 23.0f; wx += cellSize) {
                if (wx <= -halfExtent + cellSize || wx >= halfExtent - cellSize ||
                    wz <= -halfExtent + cellSize || wz >= halfExtent - cellSize) {
                    continue;
                }
                const auto c = snow.sampleAt(wx, wz);
                peakBermM = std::max(peakBermM, c.berm_height_m);
                if (c.cleared_factor > 0.55f) {
                    continue; // Tire rut walls intentionally drop cleanly below berm shoulder
                }
                const auto nx = snow.sampleAt(wx + cellSize, wz);
                const auto nz = snow.sampleAt(wx, wz + cellSize);
                if (nx.cleared_factor <= 0.55f) {
                    maxObservedDeltaM = std::max(maxObservedDeltaM, std::abs(c.berm_height_m - nx.berm_height_m));
                }
                if (nz.cleared_factor <= 0.55f) {
                    maxObservedDeltaM = std::max(maxObservedDeltaM, std::abs(c.berm_height_m - nz.berm_height_m));
                }
                ++checkedCells;
            }
        }
        assert(checkedCells > 100);
        assert(peakBermM > 0.08f);
        assert(maxObservedDeltaM <= maxNeighborDelta);

        // Fresh straight wheel tracks remain deeply cleared & low-berm even after curved repose relaxation
        const float checkTheta = static_cast<float>(totalSteps - 4) * dTheta;
        const float checkDirX = -std::sin(checkTheta);
        const float checkDirZ = std::cos(checkTheta);
        const float checkRightX = std::cos(checkTheta);
        const float checkRightZ = std::sin(checkTheta);
        const float checkBx = centerX + checkRightX * turnRadius - checkDirX * 0.82f;
        const float checkBz = centerZ + checkRightZ * turnRadius - checkDirZ * 0.82f;
        const auto outerRut = snow.sampleAt(checkBx + checkRightX * 0.76f, checkBz + checkRightZ * 0.76f);
        assert(outerRut.cleared_factor > 0.65f);
        assert(outerRut.berm_height_m < 0.04f);
    }

    // 12. PhysicsWorld plowing builds bumper pile/mound that stays parked and melts above 0 C
    {
        PhysicsConfig pCfg{};
        pCfg.start_paused = false;
        auto pwOpt = PhysicsWorld::create(pCfg, err);
        assert(pwOpt.has_value());
        PhysicsWorld& pw = *pwOpt;
        assert(pw.createTerrainCollider(*terrain, err));

        const float startX = 6.0f;
        const float startZ = 4.0f;
        const float groundY = terrain->sampleHeight(startX, startZ);
        VehicleSuspensionConfig vCfg{};
        vCfg.chassis.initial_position = {startX, groundY + 0.08f, startZ};
        assert(pw.createSuspendedVehicle(vCfg, err));

        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(0.48f, 0.0f);
        pw.setSnowAccumulationSystem(&snow);
        pw.setLowRange(true);
        pw.setDriveTarget(1.0f);

        bool sawActivelyPlowing = false;
        float peakBumperPileM3 = 0.0f;
        for (int i = 0; i < 120; ++i) {
            assert(pw.stepFixed(1.0f / 60.0f));
            const auto& vt = pw.vehicleTelemetry();
            sawActivelyPlowing = sawActivelyPlowing || vt.actively_plowing_snow;
            peakBumperPileM3 = std::max(peakBumperPileM3, vt.bumper_snow_pile_m3);
        }
        assert(sawActivelyPlowing);
        assert(peakBumperPileM3 > 0.05f);

        // Brake to rest; mound ahead of bumper stays intact while air temp remains freezing
        pw.setDriveTarget(0.0f);
        for (int i = 0; i < 45; ++i) {
            assert(pw.stepFixed(1.0f / 60.0f));
        }
        const auto posParked = pw.chassisPosition();
        // Sample mound around stopped front area
        float parkedBermMax = 0.0f;
        for (float dz = -2.6f; dz <= 2.6f; dz += 0.35f) {
            for (float dx = -2.0f; dx <= 2.0f; dx += 0.35f) {
                parkedBermMax = std::max(parkedBermMax, snow.sampleAt(posParked[0] + dx, posParked[2] + dz).berm_height_m);
            }
        }
        assert(parkedBermMax > 0.06f);

        // Warm air temperature above 0 C melts both snowpack and parked berm down to 0
        for (int s = 0; s < 300; ++s) {
            snow.update(12.0f, 0.0f, 0.0f, 0.10f, nullptr);
        }
        assert(snow.depthMeters() < 0.005f);
        assert(snow.sampleAt(posParked[0], posParked[2] - 2.0f).berm_height_m < 0.01f);
    }

    // 13. Two-regime snow spray: dry snow emits soft billboard powder plumes (minimal rigid flecks); wet snow adds zero-bounce clumps
    {
        auto runSpray = [&](float wetness, std::size_t& outPlumes, std::size_t& outFrags, float& outMaxBounce) {
            DirtClodSystem clods;
            DirtClodUpdateInput in{};
            in.valid = true;
            in.paused = false;
            in.terrain = &(*terrain);
            in.vehicle_obb.valid = true;
            in.vehicle_obb.linear_velocity = {0.0f, 0.0f, -2.5f};

            SurfaceMaterialSample snowMat{};
            snowMat.base_color = {0.92f - 0.18f * wetness, 0.95f - 0.18f * wetness, 0.98f - 0.16f * wetness};
            snowMat.color_jitter = 0.04f;
            snowMat.size_scale = 0.65f;
            snowMat.flatten_y = 0.68f;
            snowMat.air_drag = 2.0f - 0.8f * wetness;
            snowMat.bounce = 0.0f;
            snowMat.spawn_rate_scale = 1.0f;
            snowMat.roughness = 0.85f;
            snowMat.snow_powder_factor = 1.0f;
            snowMat.snow_wetness = wetness;

            for (std::size_t w = 0; w < 4; ++w) {
                in.wheels[w].has_contact = true;
                in.wheels[w].world_pos = {((w % 2) == 0 ? -0.76f : 0.76f), terrain->sampleHeight(0.0f, 0.0f), (w < 2 ? -1.18f : 1.18f)};
                in.wheels[w].angular_velocity_rad_s = 12.0f;
                in.wheels[w].longitudinal_world = {0.0f, 0.0f, -1.0f};
                in.wheels[w].wheel_velocity_mps = {0.0f, 0.0f, -2.5f};
                in.wheels[w].surface = snowMat;
            }
            in.bumper_sprays[0] = {true, {-0.875f, terrain->sampleHeight(-0.875f, -1.9f) + 0.45f, -1.9f}, {-0.92f, 0.0f, -0.38f}, 2.5f, 0.25f, snowMat, 0.22f};
            in.bumper_sprays[1] = {true, { 0.875f, terrain->sampleHeight( 0.875f, -1.9f) + 0.45f, -1.9f}, { 0.92f, 0.0f, -0.38f}, 2.5f, 0.25f, snowMat, 0.22f};

            for (int step = 0; step < 30; ++step) {
                clods.update(in, 0.03f);
            }
            outPlumes = clods.activeSnowPlumeCount();
            outFrags = clods.activeFragmentCount();
            outMaxBounce = 0.0f;
            for (const auto& f : clods.fragments()) {
                if (f.active) {
                    outMaxBounce = std::max(outMaxBounce, f.bounce);
                }
            }
            bool sawPowderBillboards = false;
            for (const auto& p : clods.snowPlumes()) {
                if (p.active && p.is_snow_plume && p.current_size_m > p.start_size_m) {
                    sawPowderBillboards = true;
                    break;
                }
            }
            assert(sawPowderBillboards);
        };

        std::size_t dryPlumes = 0, dryFrags = 0;
        float dryBounce = 1.0f;
        runSpray(0.05f, dryPlumes, dryFrags, dryBounce);
        assert(dryPlumes > 25u);
        assert(dryPlumes >= dryFrags * 3u);
        assert(dryBounce == 0.0f);

        std::size_t wetPlumes = 0, wetFrags = 0;
        float wetBounce = 1.0f;
        runSpray(0.85f, wetPlumes, wetFrags, wetBounce);
        assert(wetPlumes > 10u);
        assert(wetFrags > dryFrags);
        assert(wetBounce == 0.0f);
    }

    // 14. Progressive grille -> hood front-to-back snow wave, parked persistence, and above-0 C melt
    {
        VehicleFrontSnowState fs{};
        // Initial deep forward plowing: grille packs up first before hood wave catches up
        for (int s = 0; s < 15; ++s) {
            stepVehicleFrontSnow(fs, 0.56f, 0.36f, 0.05f, 2.8f, true, 0.24f, 0.26f, -8.0f, 0.0f, 0.56f, 0.05f);
        }
        assert(fs.grille_snow_pack > 0.30f);
        assert(fs.grille_snow_pack > fs.hood_snow_wave);

        // Continued plowing pushes hood_snow_wave monotonically rearward + dry windshield dust
        const float hoodMid = fs.hood_snow_wave;
        for (int s = 0; s < 50; ++s) {
            const float prevHood = fs.hood_snow_wave;
            stepVehicleFrontSnow(fs, 0.56f, 0.36f, 0.05f, 2.8f, true, 0.24f, 0.26f, -8.0f, 0.0f, 0.56f, 0.05f);
            assert(fs.hood_snow_wave >= prevHood);
        }
        assert(fs.hood_snow_wave > hoodMid + 0.15f);
        assert(fs.hood_snow_wave > 0.65f);
        assert(fs.windshield_snow_dust > 0.35f);

        // Parking at sub-zero temperature keeps grille, hood, and windshield snow completely intact
        const VehicleFrontSnowState parkedSnapshot = fs;
        for (int s = 0; s < 60; ++s) {
            stepVehicleFrontSnow(fs, 0.56f, 0.36f, 0.05f, 0.0f, false, 0.0f, 0.0f, -8.0f, 0.0f, 0.56f, 0.05f);
        }
        assert(std::abs(fs.grille_snow_pack - parkedSnapshot.grille_snow_pack) < 1.0e-5f);
        assert(std::abs(fs.hood_snow_wave - parkedSnapshot.hood_snow_wave) < 1.0e-5f);
        assert(std::abs(fs.windshield_snow_dust - parkedSnapshot.windshield_snow_dust) < 1.0e-5f);

        // Above 0 C melts all three cleanly to zero
        for (int s = 0; s < 300; ++s) {
            stepVehicleFrontSnow(fs, 0.0f, 0.36f, 0.05f, 0.0f, false, 0.0f, 0.0f, 12.0f, 0.0f, 0.0f, 0.05f);
        }
        assert(fs.grille_snow_pack == 0.0f);
        assert(fs.hood_snow_wave == 0.0f);
        assert(fs.windshield_snow_dust == 0.0f);
    }

    // 15. In-place pivot hull snow sweeping (MT-LB 6.45x2.86m -> r=hypot(1.43, 3.225) ~ 3.53m)
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(1.10f, 0.15f);

        const float halfW = 1.430f;
        const float halfL = 3.225f;
        const float underClear = 0.400f;
        const float yawRate = 0.80f;
        const float dt = 1.0f / 60.0f;
        const int steps = static_cast<int>(std::ceil((2.0f * 3.14159265f) / (yawRate * dt)));
        float angle = 0.0f;
        bool sawPlowing = false;
        float maxBerm = 0.0f;
        for (int s = 0; s < steps; ++s) {
            const float fx = -std::sin(angle);
            const float fz = -std::cos(angle);
            const auto res = snow.sweepPivotHullSnow(
                dryX, dryZ,
                fx, fz,
                halfW, halfL,
                underClear,
                0.0f, 0.0f,
                yawRate,
                dt
            );
            sawPlowing = sawPlowing || res.actively_plowing;
            maxBerm = std::max(maxBerm, res.pushed_berm_m);
            angle += yawRate * dt;
        }
        assert(sawPlowing);
        assert(maxBerm > 0.08f);

        // Front/rear/side points at r = 3.0 m (well inside r=3.53 m sweep circle) must be carved down cleanly
        const auto sN = snow.sampleAt(dryX, dryZ - 3.0f);
        const auto sS = snow.sampleAt(dryX, dryZ + 3.0f);
        const auto sE = snow.sampleAt(dryX + 3.0f, dryZ);
        const auto sW = snow.sampleAt(dryX - 3.0f, dryZ);
        assert(sN.cleared_factor > 0.50f);
        assert(sS.cleared_factor > 0.50f);
        assert(sE.cleared_factor > 0.50f);
        assert(sW.cleared_factor > 0.50f);

        // Outer perimeter ring just past r = 3.53 m must accumulate pushed berm snow
        float maxRingBerm = 0.0f;
        for (int k = 0; k < 16; ++k) {
            const float a = static_cast<float>(k) * (6.28318530f / 16.0f);
            const auto sRing = snow.sampleAt(dryX + std::cos(a) * 3.85f, dryZ + std::sin(a) * 3.85f);
            maxRingBerm = std::max(maxRingBerm, sRing.berm_height_m);
        }
        assert(maxRingBerm > 0.08f);

        // Far untouched snow must stay pristine
        const auto sFar = snow.sampleAt(dryX + 7.5f, dryZ);
        assert(sFar.cleared_factor < 0.01f);
        assert(sFar.berm_height_m < 0.01f);
    }

    // 16. Fresh snowfall rapidly buries compacted tread freshness while softening the macro furrow
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(0.18f, 0.05f);

        for (int s = 0; s < 12; ++s) {
            snow.carveWheelRut(dryX, dryZ + static_cast<float>(s) * 0.16f, 0.389f, 0.28f, 520.0f);
        }
        const auto freshRut = snow.sampleAt(dryX, dryZ + 0.80f);
        assert(freshRut.compacted_ratio > 0.60f);
        assert(freshRut.cleared_factor > 0.55f);

        // Drop ~5.5 cm of fresh powder at -8 C
        const float startDepth = snow.depthMeters();
        while (snow.depthMeters() < startDepth + 0.055f) {
            snow.update(-8.0f, 1.0f, 0.0f, 0.05f);
        }
        const auto buried = snow.sampleAt(dryX, dryZ + 0.80f);
        assert(buried.compacted_ratio < 0.05f); // Fine tread marks buried after ~4.5 cm fresh snow
        assert(buried.cleared_factor > 0.10f && buried.cleared_factor < freshRut.cleared_factor); // Shallower smooth furrow remains

        // Shelter keeps tracks directly under a parked vehicle AND at all 4 parked wheel contact patches from being buried
        SnowAccumulationSystem sheltered;
        sheltered.configure(&(*terrain), nullptr);
        sheltered.setUniformDepthForTest(0.18f, 0.05f);
        sheltered.carveWheelRutSegment(dryX - 0.76f, dryZ - 1.45f, dryX - 0.76f, dryZ - 0.90f, 0.389f, 0.28f, 520.0f);
        sheltered.carveWheelRutSegment(dryX + 0.76f, dryZ + 0.90f, dryX + 0.76f, dryZ + 1.45f, 0.389f, 0.28f, 520.0f);
        sheltered.carveWheelRutSegment(dryX, dryZ + 5.70f, dryX, dryZ + 6.30f, 0.389f, 0.28f, 520.0f);
        const auto beforeFL = sheltered.sampleAt(dryX - 0.76f, dryZ - 1.18f);
        const auto beforeRR = sheltered.sampleAt(dryX + 0.76f, dryZ + 1.18f);
        SnowVehicleFootprint fp{};
        fp.valid = true;
        fp.center_xz = {dryX, dryZ};
        fp.forward_xz = {0.0f, -1.0f};
        fp.right_xz = {1.0f, 0.0f};
        fp.half_width_m = 0.935f;
        fp.half_length_m = 2.020f;
        const float shStart = sheltered.depthMeters();
        while (sheltered.depthMeters() < shStart + 0.055f) {
            sheltered.update(-8.0f, 1.0f, 0.0f, 0.05f, &fp);
        }
        const auto afterFL = sheltered.sampleAt(dryX - 0.76f, dryZ - 1.18f);
        const auto afterRR = sheltered.sampleAt(dryX + 0.76f, dryZ + 1.18f);
        assert(afterFL.compacted_ratio > beforeFL.compacted_ratio * 0.70f);
        assert(afterRR.compacted_ratio > beforeRR.compacted_ratio * 0.70f);
        assert(afterFL.effective_depth_m - beforeFL.effective_depth_m < 0.03f);
        assert(sheltered.sampleAt(dryX, dryZ + 6.0f).compacted_ratio < 0.05f);
    }

    // 17. Full drivable terrain bounds ([-100, +100]^2): no dead zone beyond old +/-80 m border
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        assert(snow.config().world_min_x <= -100.0f && snow.config().world_min_x + snow.config().world_size_x >= 100.0f);
        assert(snow.config().world_min_z <= -100.0f && snow.config().world_min_z + snow.config().world_size_z >= 100.0f);
        snow.setUniformDepthForTest(1.63f, 0.0f);

        const float edgeX = 90.0f;
        const float edgeZ = 88.0f;
        const auto plow = snow.pushSnowBumper(edgeX, edgeZ, 0.0f, -1.0f, 1.55f, 0.40f, 1.2f, false, 0.10f, 2.0f);
        assert(plow.actively_plowing);
        snow.flattenUnderbodySnow(edgeX, edgeZ, 0.0f, -1.0f, 1.60f, 3.30f, 0.40f, true);
        const auto edgeAfter = snow.sampleAt(edgeX, edgeZ);
        assert(edgeAfter.cleared_factor > 0.70f);
        assert(edgeAfter.effective_depth_m < 0.45f);
    }

    // 18. Wheeled Defender 90 stalls against a 2.0 m snow wall instead of tunneling through it
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        snow.setUniformDepthForTest(2.00f, 0.10f);

        // Default wheeled pushSnowBumper() respects the 0.30 m per-pass cap
        snow.pushSnowBumper(dryX, dryZ, 0.0f, -1.0f, 0.875f, 0.360f, 1.0f, false, 0.10f);
        const auto afterWheeledPass = snow.sampleAt(dryX, dryZ);
        assert(afterWheeledPass.effective_depth_m > 1.60f);

        PhysicsConfig pCfg{};
        pCfg.start_paused = false;
        auto pwOpt = PhysicsWorld::create(pCfg, err);
        assert(pwOpt.has_value());
        PhysicsWorld& pw = *pwOpt;
        assert(pw.createTerrainCollider(*terrain, err));

        VehicleSuspensionConfig vCfg{};
        vCfg.chassis.initial_position = {6.0f, terrain->sampleHeight(6.0f, 4.0f) + 0.08f, 4.0f};
        assert(pw.createSuspendedVehicle(vCfg, err));
        pw.setSnowAccumulationSystem(&snow);
        pw.setFourWheelDrive(true);
        pw.setLowRange(true);
        pw.setDiffLocks(true);
        pw.setDriveTarget(1.0f);

        const float startZ = pw.chassisPosition()[2];
        float underAfterSettle = 0.0f;
        for (int i = 0; i < 240; ++i) { // 4.0 seconds
            assert(pw.stepFixed(1.0f / 60.0f));
            if (i == 120) {
                underAfterSettle = snow.sampleAt(pw.chassisPosition()[0], pw.chassisPosition()[2]).effective_depth_m;
            }
        }
        const auto tel = pw.vehicleTelemetry();
        const float underEnd = snow.sampleAt(pw.chassisPosition()[0], pw.chassisPosition()[2]).effective_depth_m;
        const float travelDist = std::abs(pw.chassisPosition()[2] - startZ);
        assert(tel.chassis_speed_mps < 0.02f);
        assert(travelDist < 0.40f);
        assert(tel.underbody_stuck_in_snow);
        assert(tel.force_budget.belly_drag_n > 2000.0f);
        assert(tel.force_budget.plow_drag_n > 2000.0f);
        assert(underEnd >= underAfterSettle - 0.05f); // No continuous wheelspin erosion while stalled
    }

    // 19. Broken ice channel clears snow permanently; refreezing with snow=0.0 leaves a bare-ice furrow
    {
        LagoonIceSystem ice;
        ice.configure(lagoon, &(*terrain));
        ice.setUniformThickness(0.14f);

        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), &ice);
        snow.setUniformDepthForTest(0.55f, 0.0f);

        // Before fracture, frozen lagoon has full snow depth
        const auto beforeBreak = snow.sampleAt(waterX, waterZ);
        assert(!beforeBreak.on_open_water && beforeBreak.on_ice && beforeBreak.effective_depth_m > 0.50f);

        // Break ice into an open-water channel and let SnowAccumulationSystem sync
        const bool fractured = ice.fractureDisc(waterX, waterZ, 1.4f, 0.0f, -1.0f, 3.0f, 1900.0f);
        assert(fractured);
        snow.clearSnowDisc(waterX, waterZ, 1.4f);
        snow.update(-12.0f, 0.0f, 0.0f, 0.10f);
        snow.update(-12.0f, 0.0f, 0.0f, 0.10f);

        // Refreeze broken wake completely with snow = 0.0
        for (int i = 0; i < 400; ++i) {
            ice.update(-15.0f, 0.10f);
            snow.update(-15.0f, 0.0f, 0.0f, 0.10f);
        }
        const auto refrozenIce = ice.sampleAt(waterX, waterZ);
        assert(refrozenIce.intact_mask > 0.70f);
        const auto afterRefreeze = snow.sampleAt(waterX, waterZ);
        assert(!afterRefreeze.on_open_water && afterRefreeze.on_ice);
        assert(afterRefreeze.effective_depth_m < 0.02f); // Snow does NOT pop back up without new snowfall
        assert(afterRefreeze.cleared_factor > 0.95f);

        // Sustained fresh snowfall (~22 cm) fills in the refrozen furrow cleanly toward surrounding level snow
        for (int i = 0; i < 380; ++i) { // ~19s at 0.012 m/s -> ~22.8 cm fresh snow
            snow.update(-15.0f, 1.0f, 0.0f, 0.05f);
        }
        const auto afterResnow = snow.sampleAt(waterX, waterZ);
        const auto surrounding = snow.sampleAt(dryX, dryZ);
        assert(afterResnow.cleared_factor < 0.02f);
        assert(afterResnow.compacted_ratio == 0.0f);
        assert(std::abs(afterResnow.effective_depth_m - surrounding.effective_depth_m) < 0.02f);
    }

    // 20. Flat equilibrium-cap snowfall (dh == 0) preserves carved furrows; real depth growth (dh > 0) buries them
    {
        SnowAccumulationSystem snow;
        snow.configure(&(*terrain), nullptr);
        const float capAtMinus5 = SnowAccumulationSystem::computeSnowEquilibriumCapMeters(-5.0f, 1.0f);
        snow.setUniformDepthForTest(capAtMinus5, 0.05f);
        snow.pushSnowBumper(dryX, dryZ, 0.0f, -1.0f, 0.90f, 0.30f, 1.5f, false, 0.10f);
        for (int s = 0; s < 10; ++s) {
            snow.carveWheelRut(dryX, dryZ + static_cast<float>(s) * 0.16f, 0.389f, 0.28f, 520.0f);
        }
        const auto beforeCapHold = snow.sampleAt(dryX, dryZ + 0.64f);
        const auto beforeBerm = snow.sampleAt(dryX + 1.25f, dryZ - 0.20f);
        assert(beforeCapHold.cleared_factor > 0.55f && beforeCapHold.compacted_ratio > 0.60f);
        assert(beforeBerm.berm_height_m > 0.01f);

        // Even with snow == 1.0, while depth_m_ stays capped at equilibrium_cap_m_ (dh == 0), furrows stay intact
        for (int i = 0; i < 360; ++i) {
            snow.update(-5.0f, 1.0f, 0.0f, 0.05f);
            assert(snow.lastStepAppliedSnowDeltaMeters() == 0.0f);
        }
        const auto afterCapHold = snow.sampleAt(dryX, dryZ + 0.64f);
        const auto afterBerm = snow.sampleAt(dryX + 1.25f, dryZ - 0.20f);
        assert(std::abs(afterCapHold.cleared_factor - beforeCapHold.cleared_factor) < 1.0e-4f);
        assert(std::abs(afterCapHold.compacted_ratio - beforeCapHold.compacted_ratio) < 1.0e-4f);
        assert(std::abs(afterBerm.berm_height_m - beforeBerm.berm_height_m) < 1.0e-4f);

        // Cooling to -20 C lifts equilibrium cap so depth genuinely grows (+22 cm of real dh > 0) and buries tracks cleanly
        const float preGrowthDepth = snow.depthMeters();
        for (int i = 0; i < 380; ++i) {
            snow.update(-20.0f, 1.0f, 0.0f, 0.05f);
        }
        assert(snow.depthMeters() > preGrowthDepth + 0.20f);
        const auto afterGrowthBury = snow.sampleAt(dryX, dryZ + 0.64f);
        assert(afterGrowthBury.cleared_factor < 0.02f);
        assert(afterGrowthBury.compacted_ratio == 0.0f);
        assert(afterGrowthBury.berm_height_m < 0.01f);
    }

    // 21. Shallow lagoon shoreline fringe cells (0.0015 m - 0.012 m) must not permanently latch
    // hasFracturedOpenWater() or stamp cleared > 0 during freezing + heavy snowfall without vehicle fracture.
    {
        TerrainData shoreTerrain{};
        shoreTerrain.config.sample_count_x = 129;
        shoreTerrain.config.sample_count_z = 129;
        shoreTerrain.config.cell_size = 1.0f;
        shoreTerrain.config.origin_x = -64.0f;
        shoreTerrain.config.origin_z = -64.0f;
        shoreTerrain.config.lagoon.enabled = true;
        shoreTerrain.config.lagoon.water_level_y = 0.0f;
        shoreTerrain.config.lagoon.world_min_x = -16.0f;
        shoreTerrain.config.lagoon.world_min_z = -16.0f;
        shoreTerrain.config.lagoon.world_size_x = 32.0f;
        shoreTerrain.config.lagoon.world_size_z = 32.0f;
        shoreTerrain.heights.assign(
            static_cast<std::size_t>(shoreTerrain.config.sample_count_x) *
            static_cast<std::size_t>(shoreTerrain.config.sample_count_z),
            0.5f
        );
        // Carve a stepped basin inside [-10, 10] x [-10, 10]:
        //   r <= 3 m: deep water (-0.80 m)
        //   3 < r <= 6 m: shallow 0.010 m fringe (< 0.015 m ice threshold)
        //   6 < r <= 9 m: ultra-shallow 0.0015 m fringe (inside (0.001, 0.002] mm window)
        for (std::uint32_t iz = 0; iz < shoreTerrain.config.sample_count_z; ++iz) {
            const float wz = shoreTerrain.config.origin_z + static_cast<float>(iz) * shoreTerrain.config.cell_size;
            for (std::uint32_t ix = 0; ix < shoreTerrain.config.sample_count_x; ++ix) {
                const float wx = shoreTerrain.config.origin_x + static_cast<float>(ix) * shoreTerrain.config.cell_size;
                const float r = std::max(std::abs(wx), std::abs(wz));
                float h = 0.5f;
                if (r <= 3.0f) {
                    h = -0.80f;
                } else if (r <= 6.0f) {
                    h = -0.010f;
                } else if (r <= 9.0f) {
                    h = -0.0015f;
                }
                shoreTerrain.heights[static_cast<std::size_t>(iz) * shoreTerrain.config.sample_count_x + ix] = h;
            }
        }

        LagoonIceSystem ice;
        ice.configure(shoreTerrain.config.lagoon, &shoreTerrain);
        SnowAccumulationSystem snow;
        snow.configure(&shoreTerrain, &ice);

        // Freeze at -8 C with active blizzard snowfall (snow = 1.0) for 20 seconds without any vehicle fracture.
        for (int i = 0; i < 400; ++i) {
            ice.update(-8.0f, 0.05f);
            snow.update(-8.0f, 1.0f, 0.0f, 0.05f);
        }

        assert(ice.diagnostics().max_thickness_m > 0.08f);
        assert(!ice.hasFracturedOpenWater());
        assert(snow.depthMeters() > 0.15f);

        const auto ice10mm = ice.sampleAt(5.5f, 0.0f);
        const auto ice1p5mm = ice.sampleAt(8.0f, 0.0f);
        assert(ice10mm.in_domain && ice10mm.water_depth_m > 0.008f && ice10mm.water_depth_m < 0.012f);
        assert(ice1p5mm.in_domain && ice1p5mm.water_depth_m > 0.001f && ice1p5mm.water_depth_m <= 0.002f);

        const auto fringe10mm = snow.sampleAt(5.5f, 0.0f);
        const auto fringe1p5mm = snow.sampleAt(8.0f, 0.0f);
        assert(!fringe10mm.on_open_water);
        assert(!fringe1p5mm.on_open_water);
        assert(fringe10mm.cleared_factor == 0.0f);
        assert(fringe1p5mm.cleared_factor == 0.0f);
    }

    std::cout << "SnowAccumulationSystem tests passed.\n";
    return 0;
}
