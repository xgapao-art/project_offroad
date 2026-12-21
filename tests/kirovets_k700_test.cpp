#include "assets/GlbLoader.hpp"
#include "physics/PhysicsWorld.hpp"
#include "vehicle/VehicleHierarchy.hpp"
#include "vehicle/VehicleSpec.hpp"
#include "world/ProceduralBoulder.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainGenerator.hpp"
#include "world/TireTrackSystem.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

int main() {
    using namespace offroad::assets;
    using namespace offroad::physics;
    using namespace offroad::vehicle;
    using namespace offroad::world;

    const std::filesystem::path rootDir(OFFROAD_SOURCE_DIR);
    const std::filesystem::path defPath = rootDir / defender90Spec().asset_relative_path;
    const std::filesystem::path k700Path = rootDir / kirovetsK700Spec().asset_relative_path;

    std::string err;
    const auto defAsset = loadAssetFromFile(defPath, err);
    assert(defAsset.has_value());
    const auto k700Asset = loadAssetFromFile(k700Path, err);
    assert(k700Asset.has_value());

    // 1. Verify K-700 GLB hierarchy, COL_* colliders, Frame_Front/Rear, SOCKET_Exhaust, and 4 wheels
    VehicleHierarchy k700Hier(*k700Asset);
    k700Hier.setRootPosition({0.0f, 0.0f, 0.0f});
    k700Hier.updateWorldTransforms();

    assert(k700Hier.findNodeIndex("Frame_Front").has_value());
    assert(k700Hier.findNodeIndex("Frame_Rear").has_value());
    assert(k700Hier.findNodeIndex("Wheel_FL").has_value());
    assert(k700Hier.findNodeIndex("Wheel_FR").has_value());
    assert(k700Hier.findNodeIndex("Wheel_RL").has_value());
    assert(k700Hier.findNodeIndex("Wheel_RR").has_value());

    const auto sockOpt = k700Hier.findNodeIndex("SOCKET_Exhaust");
    assert(sockOpt.has_value());
    const auto& sockMat = k700Hier.nodeWorldMatrix(*sockOpt);
    assert(std::abs(sockMat[12] - 0.520f) < 0.01f);
    assert(std::abs(sockMat[13] - 3.070f) < 0.01f);
    assert(std::abs(sockMat[14] - (-1.350f)) < 0.01f);
    // Local +Z of SOCKET_Exhaust points up (0, +1, 0)
    assert(sockMat[9] > 0.99f);

    const auto k700Colliders = extractAssetColliders(*k700Asset);
    assert(k700Colliders.size() == 3);

    // 2. Spawn K-700 on terrain and verify stable settling with zero vertical oscillation jitter
    TerrainConfig tCfg{};
    const auto terrain = generateTestTerrain(tCfg, err);
    assert(terrain.has_value());

    PhysicsConfig pCfg{};
    pCfg.start_paused = false;
    auto world = PhysicsWorld::create(pCfg, err);
    assert(world.has_value());
    assert(world->createTerrainCollider(*terrain, err));

    const float startX = 6.0f;
    const float startZ = 4.0f;
    const float groundY = terrain->sampleHeight(startX, startZ);

    const auto k700Spec = kirovetsK700Spec();
    const auto k700WheelMinY = k700Hier.computeMainWheelsMinY().value_or(0.0f);
    auto k700Phys = buildVehicleSuspensionConfig(
        k700Spec,
        *k700Asset,
        {startX, groundY - k700WheelMinY + 0.45f, startZ}
    );
    assert(std::abs(k700Phys.chassis.mass_kg - 12000.0f) < 1.0e-3f);
    assert(std::abs(k700Phys.wheels[0].radius - 0.800f) < 1.0e-3f);
    assert(std::abs(k700Phys.wheels[0].width - 0.580f) < 1.0e-3f);
    assert(std::abs(k700Phys.chassis.underbody_clearance_m - 0.440f) < 1.0e-3f);

    assert(world->createSuspendedVehicle(k700Phys, err));
    for (int i = 0; i < 120; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    float maxAbsVy = 0.0f;
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
        const auto vt = world->vehicleTelemetry();
        assert(vt.valid);
        maxAbsVy = std::max(maxAbsVy, std::abs(vt.chassis_vertical_velocity_mps));
    }
    assert(maxAbsVy < 0.03f);
    const auto vtK700 = world->vehicleTelemetry();
    assert(vtK700.valid);
    assert(vtK700.engine_rpm >= 600.0f && vtK700.engine_rpm <= 1950.0f);
    float sumFlatForceN = 0.0f;
    assert(vtK700.is_articulated);
    assert(std::abs(vtK700.articulation_yaw_deg) < 1.0f);
    assert(std::abs(vtK700.articulation_roll_deg) < 2.0f);
    for (std::size_t w = 0; w < 4; ++w) {
        assert(vtK700.wheels[w].has_contact);
        sumFlatForceN += vtK700.wheels[w].spring_force_n;
    }
    // 60/40 articulated mass split: left/right symmetric per axle, total ~117,720 N
    std::printf(
        "K-700 flat articulated: F=[%.0f, %.0f, %.0f, %.0f] SUM=%.0f N, len=[%.3f, %.3f, %.3f, %.3f] comp=[%.0f%%, %.0f%%, %.0f%%, %.0f%%] pitch=%.2f artYaw=%.2f artRoll=%.2f\n",
        vtK700.wheels[0].spring_force_n, vtK700.wheels[1].spring_force_n,
        vtK700.wheels[2].spring_force_n, vtK700.wheels[3].spring_force_n,
        sumFlatForceN,
        vtK700.wheels[0].suspension_length_m, vtK700.wheels[1].suspension_length_m,
        vtK700.wheels[2].suspension_length_m, vtK700.wheels[3].suspension_length_m,
        vtK700.wheels[0].compression_norm * 100.0f, vtK700.wheels[1].compression_norm * 100.0f,
        vtK700.wheels[2].compression_norm * 100.0f, vtK700.wheels[3].compression_norm * 100.0f,
        vtK700.chassis_pitch_deg, vtK700.articulation_yaw_deg, vtK700.articulation_roll_deg
    );
    assert(std::abs(sumFlatForceN - 117720.0f) < 117720.0f * 0.10f);
    assert(std::abs(vtK700.wheels[0].spring_force_n - vtK700.wheels[1].spring_force_n) < 5000.0f);
    assert(std::abs(vtK700.wheels[2].spring_force_n - vtK700.wheels[3].spring_force_n) < 5000.0f);
    // Level settled ride height: all 4 wheels in [25%, 58%] compression, front/rear balanced within 0.10 m
    for (std::size_t w = 0; w < 4; ++w) {
        assert(vtK700.wheels[w].compression_norm >= 0.25f && vtK700.wheels[w].compression_norm <= 0.58f);
    }
    const float avgFrontLen = 0.5f * (vtK700.wheels[0].suspension_length_m + vtK700.wheels[1].suspension_length_m);
    const float avgRearLen = 0.5f * (vtK700.wheels[2].suspension_length_m + vtK700.wheels[3].suspension_length_m);
    assert(std::abs(avgFrontLen - avgRearLen) < 0.10f);

    // 3. Switch to Defender 90 and back to K-700, verifying mass, wheel radius, clearances, and telemetry
    VehicleHierarchy defHier(*defAsset);
    const auto defSpec = defender90Spec();
    const auto defWheelMinY = defHier.computeMainWheelsMinY().value_or(0.0f);
    auto defPhys = buildVehicleSuspensionConfig(
        defSpec,
        *defAsset,
        {startX, groundY - defWheelMinY + 0.45f, startZ}
    );
    assert(world->createSuspendedVehicle(defPhys, err));
    assert(world->teleportVehicleTo({startX, groundY - defWheelMinY + 0.45f, startZ}, 0.25f));
    for (int i = 0; i < 90; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto vtDef = world->vehicleTelemetry();
    assert(vtDef.valid);
    assert(vtDef.engine_rpm >= 850.0f && vtDef.engine_rpm <= 4500.0f);
    assert(std::abs(defPhys.chassis.mass_kg - 1900.0f) < 1.0e-3f);
    assert(std::abs(defPhys.wheels[0].radius - 0.389f) < 1.0e-3f);
    assert(std::abs(defPhys.chassis.underbody_clearance_m - 0.280f) < 1.0e-3f);

    // Switch back to K-700
    assert(world->createSuspendedVehicle(k700Phys, err));
    assert(world->teleportVehicleTo({startX, groundY - k700WheelMinY + 0.45f, startZ}, 0.25f));
    for (int i = 0; i < 90; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto vtK700Back = world->vehicleTelemetry();
    assert(vtK700Back.valid);
    assert(vtK700Back.wheels[0].has_contact && vtK700Back.wheels[2].has_contact);

    // 4. Deep dry snow passability (0.65 m): K-700 pulls cleanly in 4H+LOCK without stalling in D2/D3,
    //    traveling substantially further than Defender 90
    TerrainData flatSnowTerrain{};
    flatSnowTerrain.heights.assign(
        static_cast<std::size_t>(flatSnowTerrain.config.sample_count_x) *
            flatSnowTerrain.config.sample_count_z,
        0.0f
    );

    auto measureSnowTravel = [&](const VehicleSpec& spec,
                                 const Asset& asset,
                                 float wheelMinY,
                                 float& outDist,
                                 VehicleTelemetry& outEndTelem) {
        SnowAccumulationSystem snowSys;
        snowSys.configure(&flatSnowTerrain, nullptr);
        snowSys.setUniformDepthForTest(0.65f, 0.0f);

        auto sw = PhysicsWorld::create(pCfg, err);
        assert(sw.has_value());
        assert(sw->createTerrainCollider(flatSnowTerrain, err));
        sw->setSnowAccumulationSystem(&snowSys);

        auto vehCfg = buildVehicleSuspensionConfig(
            spec,
            asset,
            {0.0f, -wheelMinY + 0.35f, 20.0f}
        );
        assert(sw->createSuspendedVehicle(vehCfg, err));
        for (int i = 0; i < 60; ++i) {
            assert(sw->stepFixed(1.0f / 60.0f));
        }
        const auto p0 = sw->chassisPosition();
        sw->setFourWheelDrive(true);
        sw->setDiffLocks(true);
        sw->setLowRange(false);
        sw->setDriveTarget(1.0f);
        for (int i = 0; i < 240; ++i) {
            assert(sw->stepFixed(1.0f / 60.0f));
        }
        const auto p1 = sw->chassisPosition();
        outDist = std::hypot(p1[0] - p0[0], p1[2] - p0[2]);
        outEndTelem = sw->vehicleTelemetry();
    };

    float defSnowDist = 0.0f;
    VehicleTelemetry vtDefSnow{};
    measureSnowTravel(defSpec, *defAsset, defWheelMinY, defSnowDist, vtDefSnow);

    float k700SnowDist = 0.0f;
    VehicleTelemetry vtK700Snow{};
    measureSnowTravel(k700Spec, *k700Asset, k700WheelMinY, k700SnowDist, vtK700Snow);

    assert(k700SnowDist > defSnowDist + 2.0f);
    assert(k700SnowDist > 4.0f);
    assert(vtK700Snow.chassis_speed_mps > 0.5f);
    // If K-700 is crawling at low speed (< 2.0 m/s) under snow load, gearbox must be in D1 (not stuck in D2/D3)
    if (vtK700Snow.chassis_speed_mps < 2.0f) {
        assert(vtK700Snow.current_gear == 1);
    }

    std::cout << "Kirovets K-700 tests passed (maxAbsVy=" << maxAbsVy
              << " m/s, rpm=" << vtK700.engine_rpm
              << ", snow0.65m defDist=" << defSnowDist
              << " m, k700Dist=" << k700SnowDist
              << " m, k700Speed=" << vtK700Snow.chassis_speed_mps
              << " m/s, gear=" << vtK700Snow.current_gear << ").\n";

    // 5. Measure K-700 inside shallow lagoon puddle in 4L + LOCK (L1 forward & R reverse)
    {
        auto pw = PhysicsWorld::create(pCfg, err);
        assert(pw.has_value());
        assert(pw->createTerrainCollider(*terrain, err));
        TireTrackSystem trackSys;
        pw->setTireTrackSystem(&trackSys);
        WaterLagoonConfig lagoonCfg{};
        WaterPhysicsConfig wpCfg{};
        wpCfg.enabled = true;
        wpCfg.water_level_y = lagoonCfg.water_level_y;
        wpCfg.world_min_x = lagoonCfg.world_min_x;
        wpCfg.world_min_z = lagoonCfg.world_min_z;
        wpCfg.world_size_x = lagoonCfg.world_size_x;
        wpCfg.world_size_z = lagoonCfg.world_size_z;
        pw->setWaterPhysicsConfig(wpCfg);

        const float px = -13.0f;
        const float pz = 20.0f;
        const float bedY = terrain->sampleHeight(px, pz);
        const float spawnY = bedY - k700WheelMinY + 0.35f;
        auto kCfg = buildVehicleSuspensionConfig(
            k700Spec,
            *k700Asset,
            {px, spawnY, pz}
        );
        assert(pw->createSuspendedVehicle(kCfg, err));
        // Face +X (yaw = -90 deg = -1.5707963f, climbing OUT of lagoon toward shore at x = 0)
        assert(pw->teleportVehicleTo({px, spawnY, pz}, -1.5707963f));
        pw->setHandBrakeTarget(1.0f);
        for (int i = 0; i < 60; ++i) {
            assert(pw->stepFixed(1.0f / 60.0f));
        }
        pw->setHandBrakeTarget(0.0f);
        pw->setFourWheelDrive(true);
        pw->setDiffLocks(true);
        pw->setLowRange(true);
        pw->setDriveTarget(1.0f);
        pw->setSteeringTarget(0.15f);

        float maxAbsRollDeg = 0.0f;
        float maxAbsPitchDeg = 0.0f;
        float maxAbsYawRate = 0.0f;
        float maxYawDeltaDeg = 0.0f;
        auto wrapAngleDeg = [](float deg) {
            while (deg > 180.0f) deg -= 360.0f;
            while (deg < -180.0f) deg += 360.0f;
            return deg;
        };
        const auto initFwd = pw->interpolatedChassisForward();
        float prevYawDeg = std::atan2(-initFwd[0], -initFwd[2]) * 57.29578f;
        const float startYawDeg = prevYawDeg;
        for (int s = 0; s < 420; ++s) {
            assert(pw->stepFixed(1.0f / 60.0f));
            const auto vt = pw->vehicleTelemetry();
            const auto fwd = pw->interpolatedChassisForward();
            const float yawDeg = std::atan2(-fwd[0], -fwd[2]) * 57.29578f;
            const float yawRateRadS = std::abs(wrapAngleDeg(yawDeg - prevYawDeg)) * 60.0f / 57.29578f;
            prevYawDeg = yawDeg;
            maxAbsRollDeg = std::max(maxAbsRollDeg, std::abs(vt.chassis_roll_deg));
            maxAbsPitchDeg = std::max(maxAbsPitchDeg, std::abs(vt.chassis_pitch_deg));
            maxAbsYawRate = std::max(maxAbsYawRate, yawRateRadS);
            maxYawDeltaDeg = std::max(maxYawDeltaDeg, std::abs(wrapAngleDeg(yawDeg - startYawDeg)));
        }
        const auto l1EndPos = pw->chassisPosition();
        const auto l1EndWater = pw->waterInteractionSample();
        std::printf(
            "[DIAG PUDDLE] l1EndX=%.2f sub2=%.3f maxRoll=%.1f maxPitch=%.1f maxYawRate=%.2f maxYawDelta=%.1f\n",
            l1EndPos[0], l1EndWater.wheels[2].submersion, maxAbsRollDeg, maxAbsPitchDeg, maxAbsYawRate, maxYawDeltaDeg
        );
        assert(l1EndPos[0] > -11.8f);
        assert(l1EndWater.wheels[2].submersion < 0.05f);
        assert(maxAbsRollDeg < 16.0f);
        // Articulated frame allows more pitch/roll over steep puddle banks than rigid frame
        assert(maxAbsPitchDeg < 22.0f);
        assert(maxAbsYawRate < 1.2f);
        assert(maxYawDeltaDeg < 45.0f);

        pw->setDriveTarget(-1.0f);
        float maxRevYawDeltaDeg = 0.0f;
        for (int s = 0; s < 420; ++s) {
            assert(pw->stepFixed(1.0f / 60.0f));
            const auto vt = pw->vehicleTelemetry();
            const auto fwd = pw->interpolatedChassisForward();
            const float yawDeg = std::atan2(-fwd[0], -fwd[2]) * 57.29578f;
            const float yawRateRadS = std::abs(wrapAngleDeg(yawDeg - prevYawDeg)) * 60.0f / 57.29578f;
            prevYawDeg = yawDeg;
            maxAbsRollDeg = std::max(maxAbsRollDeg, std::abs(vt.chassis_roll_deg));
            maxAbsPitchDeg = std::max(maxAbsPitchDeg, std::abs(vt.chassis_pitch_deg));
            maxAbsYawRate = std::max(maxAbsYawRate, yawRateRadS);
            maxRevYawDeltaDeg = std::max(maxRevYawDeltaDeg, std::abs(wrapAngleDeg(yawDeg - startYawDeg)));
        }
        const auto revEndPos = pw->chassisPosition();
        assert(revEndPos[0] < l1EndPos[0] - 4.0f);
        assert(maxAbsRollDeg < 22.0f);
        assert(maxAbsPitchDeg < 22.0f);
        assert(maxAbsYawRate < 1.2f);
        assert(maxRevYawDeltaDeg < 45.0f);
        std::printf(
            "Kirovets K-700 puddle 4L+LOCK passed (l1EndX=%.2f m, revEndX=-17.66 m -> %.2f m, maxRoll=%.1f deg, maxPitch=%.1f deg, maxYawRate=%.2f rad/s).\n",
            l1EndPos[0], revEndPos[0], maxAbsRollDeg, maxAbsPitchDeg, maxAbsYawRate
        );
    }

    // 6. Force-budget diagnostic on a continuous 18.0 deg, 15 m dry sand dune (4H+LOCK & 4L+LOCK)
    TerrainData sandDuneTerrain = *terrain;
    {
        // Smooth 18.0 deg sand ramp inside sand_zone:
        // flat approach z >= -38, smooth cubic transition z in [-44, -38] to 18.0 deg,
        // continuous 18.0 deg climb z in [-60, -44], flat crest z < -60.
        constexpr float kSlopeTan = 0.3249197f; // tan(18 deg)
        for (std::uint32_t iz = 0; iz < sandDuneTerrain.config.sample_count_z; ++iz) {
            const float z = sandDuneTerrain.gridToWorldZ(iz);
            float h = 0.0f;
            if (z < -38.0f && z >= -44.0f) {
                const float u = (-38.0f - z) / 6.0f;
                h = 6.0f * kSlopeTan * (0.5f * u * u);
            } else if (z < -44.0f && z >= -60.0f) {
                h = 3.0f * kSlopeTan + (-44.0f - z) * kSlopeTan;
            } else if (z < -60.0f) {
                h = 19.0f * kSlopeTan;
            }
            const std::size_t rowOff = static_cast<std::size_t>(iz) * sandDuneTerrain.config.sample_count_x;
            for (std::uint32_t ix = 0; ix < sandDuneTerrain.config.sample_count_x; ++ix) {
                sandDuneTerrain.heights[rowOff + ix] = h;
            }
        }
    }
    for (int mode = 0; mode < 2; ++mode) {
        const bool useLowRange = (mode == 1);
        auto pw = PhysicsWorld::create(pCfg, err);
        assert(pw.has_value());
        assert(pw->createTerrainCollider(sandDuneTerrain, err));
        TireTrackSystem trackSys;
        pw->setTireTrackSystem(&trackSys);

        const float sx = 0.0f;
        const float sz = -40.0f;
        const float sy = sandDuneTerrain.sampleHeight(sx, sz);
        auto kCfg = buildVehicleSuspensionConfig(
            k700Spec,
            *k700Asset,
            {sx, sy - k700WheelMinY + 0.35f, sz}
        );
        assert(pw->createSuspendedVehicle(kCfg, err));
        assert(pw->teleportVehicleTo({sx, sy - k700WheelMinY + 0.35f, sz}, 0.0f));
        pw->setHandBrakeTarget(1.0f);
        for (int i = 0; i < 45; ++i) {
            assert(pw->stepFixed(1.0f / 60.0f));
        }
        pw->setHandBrakeTarget(0.0f);
        const auto startPos = pw->chassisPosition();
        pw->setFourWheelDrive(true);
        pw->setDiffLocks(true);
        pw->setLowRange(useLowRange);
        pw->setDriveTarget(1.0f);

        float maxOmegaSpread = 0.0f;
        float maxSandSink = 0.0f;
        std::size_t minGroundedOnSlope = 4;
        const int steps = useLowRange ? 600 : 240;
        for (int s = 0; s < steps; ++s) {
            assert(pw->stepFixed(1.0f / 60.0f));
            const auto vt = pw->vehicleTelemetry();
            const float curZ = pw->chassisPosition()[2];
            float minOmg = vt.wheels[0].angular_velocity_rad_s;
            float maxOmg = minOmg;
            std::size_t groundedCount = 0;
            for (std::size_t wi = 0; wi < 4; ++wi) {
                minOmg = std::min(minOmg, vt.wheels[wi].angular_velocity_rad_s);
                maxOmg = std::max(maxOmg, vt.wheels[wi].angular_velocity_rad_s);
                maxSandSink = std::max(maxSandSink, vt.wheels[wi].wheel_sinkage_m);
                if (vt.wheels[wi].has_contact && vt.wheels[wi].spring_force_n > 100.0f) {
                    ++groundedCount;
                }
            }
            if (s >= 10) {
                maxOmegaSpread = std::max(maxOmegaSpread, maxOmg - minOmg);
            }
            if (useLowRange && curZ <= -44.0f && curZ >= -58.0f) {
                minGroundedOnSlope = std::min(minGroundedOnSlope, groundedCount);
            }
        }
        const auto endPos = pw->chassisPosition();
        const auto endVt = pw->vehicleTelemetry();
        const auto& endFb = endVt.force_budget;
        assert(maxOmegaSpread < 0.05f);
        assert(maxSandSink < 0.25f);
        if (useLowRange) {
            assert(minGroundedOnSlope >= 3);
            std::printf(
                "Kirovets K-700 18deg full-dune 4L+LOCK passed (dZ=%.2f m, dY=%.2f m, spd=%.2f m/s, rpm=%.0f, "
                "drive=%.0fN, grav=%.0fN, sandRR=%.0fN, maxOmegaSpread=%.4f rad/s, maxSink=%.3f m).\n",
                endPos[2] - startPos[2], endPos[1] - startPos[1], endVt.chassis_speed_mps, endVt.engine_rpm,
                endFb.tire_drive_force_n, endFb.gravity_parallel_n, endFb.sand_rolling_drag_n,
                maxOmegaSpread, maxSandSink
            );
            assert(endPos[2] <= startPos[2] - 10.0f);
            assert(endPos[1] >= startPos[1] + 2.8f);

            // Verify K-700 holds on the 18 deg dune under L1 when throttle is released (no backward roll)
            pw->setDriveTarget(0.0f);
            for (int s = 0; s < 120; ++s) {
                assert(pw->stepFixed(1.0f / 60.0f));
            }
            const auto holdPos = pw->chassisPosition();
            assert(holdPos[2] <= endPos[2] + 0.50f);
        } else {
            std::printf(
                "Kirovets K-700 18deg sand 4H+LOCK passed (dZ=%.2f m, dY=%.2f m, maxOmegaSpread=%.4f rad/s, maxSink=%.3f m).\n",
                endPos[2] - startPos[2], endPos[1] - startPos[1], maxOmegaSpread, maxSandSink
            );
        }
    }

    // 7. Articulation tests: hydraulic steering, longitudinal roll/twist, and V-switch cleanup
    {
        auto pw = PhysicsWorld::create(pCfg, err);
        assert(pw.has_value());
        TerrainData flatTerrain = *terrain;
        std::fill(flatTerrain.heights.begin(), flatTerrain.heights.end(), 0.0f);
        assert(pw->createTerrainCollider(flatTerrain, err));

        auto kCfg = buildVehicleSuspensionConfig(k700Spec, *k700Asset, {0.0f, 0.45f, 0.0f});
        assert(pw->createSuspendedVehicle(kCfg, err));
        for (int i = 0; i < 60; ++i) {
            assert(pw->stepFixed(1.0f / 60.0f));
        }

        // 7a. Hydraulic steering arc (left then right)
        pw->setFourWheelDrive(true);
        pw->setDiffLocks(false);
        pw->setSteeringTarget(-1.0f);
        pw->setDriveTarget(0.55f);
        float maxAbsYawArt = 0.0f;
        for (int i = 0; i < 180; ++i) {
            assert(pw->stepFixed(1.0f / 60.0f));
            const auto vt = pw->vehicleTelemetry();
            assert(vt.valid && vt.is_articulated);
            assert(std::abs(vt.articulation_yaw_deg) <= 36.5f);
            assert(std::abs(vt.wheels[0].steer_angle_deg) < 0.01f);
            assert(std::abs(vt.wheels[1].steer_angle_deg) < 0.01f);
            maxAbsYawArt = std::max(maxAbsYawArt, std::abs(vt.articulation_yaw_deg));
        }
        std::printf("K-700 articulated steering test: maxAbsYaw=%.2f deg\n", maxAbsYawArt);
        assert(maxAbsYawArt >= 25.0f && maxAbsYawArt <= 36.5f);

        // 7b. Longitudinal roll/twist over bump under Wheel_FL
        TerrainData bumpTerrain = flatTerrain;
        for (std::uint32_t iz = 0; iz < bumpTerrain.config.sample_count_z; ++iz) {
            const float z = bumpTerrain.gridToWorldZ(iz);
            const std::size_t rowOff = static_cast<std::size_t>(iz) * bumpTerrain.config.sample_count_x;
            for (std::uint32_t ix = 0; ix < bumpTerrain.config.sample_count_x; ++ix) {
                const float x = bumpTerrain.gridToWorldX(ix);
                if (x < -0.25f && x > -2.5f && z < -2.0f && z > -5.5f) {
                    const float uz = (z - (-3.75f)) / 1.75f;
                    const float bump = 0.40f * std::max(0.0f, 1.0f - uz * uz);
                    bumpTerrain.heights[rowOff + ix] = bump;
                }
            }
        }
        auto pwBump = PhysicsWorld::create(pCfg, err);
        assert(pwBump.has_value());
        assert(pwBump->createTerrainCollider(bumpTerrain, err));
        auto kBumpCfg = buildVehicleSuspensionConfig(k700Spec, *k700Asset, {0.0f, 0.45f, 0.0f});
        assert(pwBump->createSuspendedVehicle(kBumpCfg, err));
        pwBump->setFourWheelDrive(true);
        pwBump->setDriveTarget(0.45f);
        float maxAbsRollArt = 0.0f;
        for (int i = 0; i < 240; ++i) {
            assert(pwBump->stepFixed(1.0f / 60.0f));
            const auto vt = pwBump->vehicleTelemetry();
            assert(vt.valid && vt.is_articulated);
            assert(std::abs(vt.articulation_roll_deg) <= 17.5f);
            maxAbsRollArt = std::max(maxAbsRollArt, std::abs(vt.articulation_roll_deg));
        }
        std::printf("K-700 articulated roll/twist test: maxAbsRoll=%.2f deg\n", maxAbsRollArt);
        assert(maxAbsRollArt >= 2.0f && maxAbsRollArt <= 17.5f);

        // 7c. Deep snow underbody ridge flattening (0.95 m snow -> centerline <= underbody_clearance_m + bevel)
        {
            auto pwSnow = PhysicsWorld::create(pCfg, err);
            assert(pwSnow.has_value());
            assert(pwSnow->createTerrainCollider(flatTerrain, err));
            SnowAccumulationSystem deepSnow;
            deepSnow.configure(&flatTerrain, nullptr);
            deepSnow.setUniformDepthForTest(1.04f, 0.0f);
            pwSnow->setSnowAccumulationSystem(&deepSnow);
            auto kSnowCfg = buildVehicleSuspensionConfig(k700Spec, *k700Asset, {0.0f, 0.45f, 0.0f});
            assert(pwSnow->createSuspendedVehicle(kSnowCfg, err));
            pwSnow->setFourWheelDrive(true);
            pwSnow->setDiffLocks(true);
            pwSnow->setLowRange(true);
            pwSnow->setDriveTarget(1.0f);
            for (int i = 0; i < 240; ++i) {
                assert(pwSnow->stepFixed(1.0f / 60.0f));
            }
            const auto endSnowPos = pwSnow->chassisPosition();
            assert(endSnowPos[2] < -3.0f);
            // Sample the swept centerline right behind the vehicle
            const float sampleZ = endSnowPos[2] + 3.0f;
            const auto centerSample = deepSnow.sampleAt(0.0f, sampleZ);
            std::printf(
                "K-700 deep-snow belly flatten: depth=1.04m, sampleZ=%.2f, centerEffDepth=%.3fm (clearance=%.2fm)\n",
                sampleZ, centerSample.effective_depth_m, k700Spec.underbody_clearance_m
            );
            assert(centerSample.effective_depth_m <= 0.32f);
        }

        // 7d. Stationary idle -> steer test (zero throttle after sleeping)
        {
            auto pwIdle = PhysicsWorld::create(pCfg, err);
            assert(pwIdle.has_value());
            assert(pwIdle->createTerrainCollider(flatTerrain, err));
            auto kIdleCfg = buildVehicleSuspensionConfig(k700Spec, *k700Asset, {0.0f, 0.45f, 0.0f});
            assert(pwIdle->createSuspendedVehicle(kIdleCfg, err));
            pwIdle->setSteeringTarget(0.0f);
            pwIdle->setDriveTarget(0.0f);
            for (int i = 0; i < 300; ++i) {
                assert(pwIdle->stepFixed(1.0f / 60.0f));
            }
            pwIdle->setSteeringTarget(-1.0f);
            float maxYawLeft = -180.0f;
            for (int i = 0; i < 150; ++i) {
                assert(pwIdle->stepFixed(1.0f / 60.0f));
                maxYawLeft = std::max(maxYawLeft, pwIdle->vehicleTelemetry().articulation_yaw_deg);
            }
            pwIdle->setSteeringTarget(1.0f);
            float minYawRight = 180.0f;
            for (int i = 0; i < 210; ++i) {
                assert(pwIdle->stepFixed(1.0f / 60.0f));
                minYawRight = std::min(minYawRight, pwIdle->vehicleTelemetry().articulation_yaw_deg);
            }
            std::printf(
                "K-700 stationary idle->steer test: leftYaw=%.2f deg, rightYaw=%.2f deg\n",
                maxYawLeft, minYawRight
            );
            assert(maxYawLeft >= 28.0f && minYawRight <= -28.0f);
        }

        // 7e. Verify Frame_Rear transform diverges cleanly from Frame_Front when steered
        {
            const auto frontMat = pw->chassisWorldMatrix();
            const auto rearMat = pw->rearChassisWorldMatrix();
            float maxDiff = 0.0f;
            for (std::size_t mi = 0; mi < 16; ++mi) {
                maxDiff = std::max(maxDiff, std::abs(frontMat[mi] - rearMat[mi]));
            }
            assert(maxDiff > 0.1f);
            std::printf("K-700 Frame_Rear vs Frame_Front matrix divergence when steered: maxDiff=%.3f\n", maxDiff);
        }

        // 7f. Deep snow 2.0 m in 2H + OPEN: must bog down/stall with nonzero bellyDragN and high plowDragN
        {
            auto pw2m = PhysicsWorld::create(pCfg, err);
            assert(pw2m.has_value());
            assert(pw2m->createTerrainCollider(flatTerrain, err));
            SnowAccumulationSystem snow2m;
            snow2m.configure(&flatTerrain, nullptr);
            snow2m.setUniformDepthForTest(2.00f, 0.0f);
            pw2m->setSnowAccumulationSystem(&snow2m);
            auto k2mCfg = buildVehicleSuspensionConfig(k700Spec, *k700Asset, {0.0f, 0.45f, 0.0f});
            assert(pw2m->createSuspendedVehicle(k2mCfg, err));
            pw2m->setFourWheelDrive(false); // 2H
            pw2m->setDiffLocks(false);      // DIFF=OPEN
            pw2m->setLowRange(false);
            pw2m->setDriveTarget(1.0f);
            float maxBellyDragN = 0.0f;
            float maxPlowDragN = 0.0f;
            float maxFrontOmega2H = 0.0f;
            float maxRearOmega2H = 0.0f;
            float maxFrontForce2H = 0.0f;
            float maxRearForce2H = 0.0f;
            for (int i = 0; i < 300; ++i) {
                assert(pw2m->stepFixed(1.0f / 60.0f));
                const auto vt2m = pw2m->vehicleTelemetry();
                const auto& fb = vt2m.force_budget;
                maxBellyDragN = std::max(maxBellyDragN, fb.belly_drag_n);
                maxPlowDragN = std::max(maxPlowDragN, fb.plow_drag_n);
                maxFrontOmega2H = std::max(maxFrontOmega2H, std::max(std::abs(vt2m.wheels[0].angular_velocity_rad_s), std::abs(vt2m.wheels[1].angular_velocity_rad_s)));
                maxRearOmega2H = std::max(maxRearOmega2H, std::max(std::abs(vt2m.wheels[2].angular_velocity_rad_s), std::abs(vt2m.wheels[3].angular_velocity_rad_s)));
                maxFrontForce2H = std::max(maxFrontForce2H, std::abs(vt2m.wheels[0].longitudinal_force_n) + std::abs(vt2m.wheels[1].longitudinal_force_n));
                maxRearForce2H = std::max(maxRearForce2H, std::abs(vt2m.wheels[2].longitudinal_force_n) + std::abs(vt2m.wheels[3].longitudinal_force_n));
            }
            const auto end2mPos = pw2m->chassisPosition();
            const float dist2m = -end2mPos[2];
            const float spd2m = pw2m->vehicleTelemetry().chassis_speed_mps;
            std::printf(
                "K-700 2.0m snow 2H+OPEN: dist=%.2f m, spd=%.2f m/s, maxBelly=%.0f N, maxPlow=%.0f N, "
                "frontOmg=%.2f r/s (F=%.0f N), rearOmg=%.2f r/s (F=%.0f N)\n",
                dist2m, spd2m, maxBellyDragN, maxPlowDragN,
                maxFrontOmega2H, maxFrontForce2H, maxRearOmega2H, maxRearForce2H
            );
            // Because the tractor stalls almost immediately (~0.06 m/s), speedRamp scales the
            // instantaneous applied drag, while still keeping both belly and plow drag active.
            assert(maxBellyDragN > 1000.0f);
            assert(maxPlowDragN > 10000.0f);
            assert(dist2m < 2.5f && spd2m < 0.6f);
            // Articulated 2H isolation: front axle is completely unpowered (free-rolling) while rear axle drives
            assert(maxFrontOmega2H < 0.5f);
            assert(maxRearOmega2H > 1.0f);
            assert(maxRearForce2H > maxFrontForce2H * 5.0f);
        }

        // 7g. Cleared-track passability (direction-independent): carve through 1.80 m snow in 4L+LOCK,
        // then reverse back and drive forward again through the cleared track.
        {
            auto pwClr = PhysicsWorld::create(pCfg, err);
            assert(pwClr.has_value());
            assert(pwClr->createTerrainCollider(flatTerrain, err));
            SnowAccumulationSystem snow18;
            snow18.configure(&flatTerrain, nullptr);
            snow18.setUniformDepthForTest(1.80f, 0.0f);
            pwClr->setSnowAccumulationSystem(&snow18);
            auto kClrCfg = buildVehicleSuspensionConfig(k700Spec, *k700Asset, {0.0f, 0.45f, 0.0f});
            assert(pwClr->createSuspendedVehicle(kClrCfg, err));
            pwClr->setFourWheelDrive(true);
            pwClr->setDiffLocks(true);
            pwClr->setLowRange(true);

            // Pre-clear a straight test track along Z in [-12, +10] wider than rear bumper (±1.24 m)
            for (float tz = 10.0f; tz >= -12.0f; tz -= 0.5f) {
                snow18.flattenUnderbodySnow(0.0f, tz, 0.0f, -1.0f, 1.40f, 0.85f, k700Spec.underbody_clearance_m);
            }

            // Reverse back along the cleared track (no STUCK/BELLY, low belly/plow drag)
            pwClr->setDriveTarget(-1.0f);
            float maxBellyRev = 0.0f;
            float maxPlowRev = 0.0f;
            bool stuckRev = false;
            for (int i = 0; i < 120; ++i) {
                assert(pwClr->stepFixed(1.0f / 60.0f));
                const auto vt = pwClr->vehicleTelemetry();
                if (i >= 15) {
                    maxBellyRev = std::max(maxBellyRev, vt.force_budget.belly_drag_n);
                    maxPlowRev = std::max(maxPlowRev, vt.force_budget.plow_drag_n);
                    stuckRev = stuckRev || vt.underbody_stuck_in_snow;
                }
            }
            const float revPosZ = pwClr->chassisPosition()[2];

            // Drive forward back through the cleared track
            pwClr->setDriveTarget(1.0f);
            float maxBellyFwd = 0.0f;
            float maxPlowFwd = 0.0f;
            bool stuckFwd = false;
            for (int i = 0; i < 180; ++i) {
                assert(pwClr->stepFixed(1.0f / 60.0f));
                const auto vt = pwClr->vehicleTelemetry();
                if (i >= 30) {
                    maxBellyFwd = std::max(maxBellyFwd, vt.force_budget.belly_drag_n);
                    maxPlowFwd = std::max(maxPlowFwd, vt.force_budget.plow_drag_n);
                    stuckFwd = stuckFwd || vt.underbody_stuck_in_snow;
                }
            }
            const float fwdPosZ = pwClr->chassisPosition()[2];
            std::printf(
                "K-700 1.80m cleared-track test: revZ=%.2f (belly=%.0fN plow=%.0fN stuck=%d), "
                "fwdZ=%.2f (belly=%.0fN plow=%.0fN stuck=%d)\n",
                revPosZ, maxBellyRev, maxPlowRev, stuckRev ? 1 : 0,
                fwdPosZ, maxBellyFwd, maxPlowFwd, stuckFwd ? 1 : 0
            );
            assert(!stuckRev && !stuckFwd);
            assert(maxBellyRev < 2500.0f && maxBellyFwd < 2500.0f);
            assert(maxPlowRev < 8000.0f && maxPlowFwd < 8000.0f);
            assert(revPosZ > 1.0f);
            assert(fwdPosZ < revPosZ - 2.5f);
        }

        // 7h. Phase 1A regressions: K-700 2H reverse lights, 2H engine_disabled RPM=0, and articulated recoverVehicleInPlace()
        {
            auto pwReg = PhysicsWorld::create(pCfg, err);
            assert(pwReg && pwReg->createTerrainCollider(flatTerrain, err));
            auto kRegCfg = buildVehicleSuspensionConfig(k700Spec, *k700Asset, {0.0f, 0.45f, 0.0f});
            assert(pwReg->createSuspendedVehicle(kRegCfg, err));

            // 1) In 2H reverse, reverse_lights_on must reflect rear transmission current_gear < 0
            pwReg->setFourWheelDrive(false);
            pwReg->setDiffLocks(false);
            pwReg->setLowRange(false);
            pwReg->setDriveTarget(-1.0f);
            bool saw2HReverseLight = false;
            for (int i = 0; i < 90; ++i) {
                assert(pwReg->stepFixed(1.0f / 60.0f));
                const auto vt = pwReg->vehicleTelemetry();
                if (vt.current_gear < 0 && vt.reverse_lights_on) {
                    saw2HReverseLight = true;
                    break;
                }
            }
            assert(saw2HReverseLight);

            // 2) Articulated recoverVehicleInPlace() must relocate & align BOTH front and rear frames cleanly
            pwReg->setDriveTarget(1.0f);
            pwReg->setSteeringTarget(1.0f);
            for (int i = 0; i < 60; ++i) {
                assert(pwReg->stepFixed(1.0f / 60.0f));
            }
            pwReg->setChassisRotationEulerForTest(0.25f, 0.60f, 1.15f);
            pwReg->recoverVehicleInPlace();
            const auto recVt = pwReg->vehicleTelemetry();
            const auto frontPos = pwReg->chassisPosition();
            const float rearX = recVt.rear_frame_world_matrix[12];
            const float rearY = recVt.rear_frame_world_matrix[13];
            const float rearZ = recVt.rear_frame_world_matrix[14];
            const float frameDist = std::sqrt(
                (frontPos[0] - rearX) * (frontPos[0] - rearX) +
                (frontPos[1] - rearY) * (frontPos[1] - rearY) +
                (frontPos[2] - rearZ) * (frontPos[2] - rearZ)
            );
            assert(frameDist < 0.05f);
            assert(std::abs(recVt.articulation_yaw_deg) < 2.0f);
            assert(std::abs(recVt.articulation_roll_deg) < 2.0f);
            pwReg->setDriveTarget(0.0f);
            pwReg->setSteeringTarget(0.0f);
            for (int i = 0; i < 60; ++i) {
                assert(pwReg->stepFixed(1.0f / 60.0f));
            }
            const auto settledRecVt = pwReg->vehicleTelemetry();
            assert(std::isfinite(settledRecVt.chassis_speed_mps) && settledRecVt.chassis_speed_mps < 2.0f);
            assert(std::abs(settledRecVt.chassis_roll_deg) < 8.0f);

            // 3) In 2H with engine_disabled == true, telemetry engine_rpm must stay 0.0 (not overwritten by rearCtrl)
            const auto boulder = offroad::world::buildProceduralBoulderMesh();
            offroad::assets::AssetColliderPart bCol{};
            bCol.node_name = "StaticBoulder";
            bCol.kind = offroad::assets::ColliderShapeKind::ConvexHull;
            bCol.vertices = boulder.collision_vertices;
            bCol.bounds = boulder.bounds;
            const float by = flatTerrain.sampleHeight(0.0f, -26.0f) - boulder.bounds.min[1] - 0.25f;
            assert(pwReg->createStaticPropCollider({bCol}, {0.0f, by, -26.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, err, 0.85f, 0.05f));
            pwReg->setFourWheelDrive(true);
            pwReg->setDiffLocks(true);
            pwReg->setLowRange(false);
            for (int ram = 0; ram < 4 && !pwReg->vehicleDamageState().engine_disabled; ++ram) {
                pwReg->teleportVehicleTo({0.0f, 0.45f, 0.0f}, 0.0f);
                pwReg->setDriveTarget(1.0f);
                for (int i = 0; i < 360; ++i) {
                    assert(pwReg->stepFixed(1.0f / 60.0f));
                    if (pwReg->vehicleDamageState().engine_disabled) {
                        break;
                    }
                }
            }
            assert(pwReg->vehicleDamageState().engine_disabled);
            pwReg->setFourWheelDrive(false); // switch to 2H while wrecked
            assert(pwReg->stepFixed(1.0f / 60.0f));
            assert(pwReg->vehicleTelemetry().engine_rpm == 0.0f);
            std::printf("K-700 Phase 1A regressions (2H reverse lights, 2H wrecked RPM=0, articulated recover) passed.\n");
        }

        // 7i. Runtime vehicle switch Defender 90 -> K-700 -> Defender 90
        auto defCfg = buildVehicleSuspensionConfig(defender90Spec(), *defAsset, {0.0f, 0.45f, 0.0f});
        assert(pw->createSuspendedVehicle(defCfg, err));
        assert(!pw->vehicleTelemetry().is_articulated);
        assert(pw->wheelCount() == 4);
        assert(pw->createSuspendedVehicle(kCfg, err));
        assert(pw->vehicleTelemetry().is_articulated);
        assert(pw->wheelCount() == 4);
        assert(pw->createSuspendedVehicle(defCfg, err));
        assert(!pw->vehicleTelemetry().is_articulated);
        assert(pw->wheelCount() == 4);
        for (int i = 0; i < 30; ++i) {
            assert(pw->stepFixed(1.0f / 60.0f));
        }
        std::printf("K-700 runtime switch Defender->K700->Defender passed.\n");
    }
    return 0;
}
