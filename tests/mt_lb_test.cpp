#include "assets/GlbLoader.hpp"
#include "physics/PhysicsWorld.hpp"
#include "vehicle/VehicleHierarchy.hpp"
#include "vehicle/VehicleSpec.hpp"
#include "vehicle/WheelTreadBaker.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainGenerator.hpp"

#include <algorithm>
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
    const std::filesystem::path mtlbPath = rootDir / mtLbSpec().asset_relative_path;

    std::string err;
    const auto defAsset = loadAssetFromFile(defPath, err);
    assert(defAsset.has_value());
    const auto k700Asset = loadAssetFromFile(k700Path, err);
    assert(k700Asset.has_value());
    const auto mtlbAsset = loadAssetFromFile(mtlbPath, err);
    assert(mtlbAsset.has_value());

    // 1. Verify VehicleSpec registry & parsing
    assert(parseVehicleKind("mtlb") == VehicleKind::MtLb);
    assert(parseVehicleKind("mt-lb") == VehicleKind::MtLb);
    assert(parseVehicleKind("mt_lb") == VehicleKind::MtLb);
    const auto spec = vehicleSpecForKind(VehicleKind::MtLb);
    assert(spec.is_tracked);
    assert(!spec.is_articulated);
    assert(std::abs(spec.mass_kg - 11900.0f) < 1.0f);

    // 2. Verify MT-LB GLB hierarchy & COL_Hull collider
    VehicleHierarchy mtlbHier(*mtlbAsset);
    mtlbHier.setRootPosition({0.0f, 0.0f, 0.0f});
    mtlbHier.updateWorldTransforms();

    assert(mtlbHier.findNodeIndex("Chassis").has_value());
    assert(mtlbHier.findNodeIndex("COL_Hull").has_value());
    assert(mtlbHier.findNodeIndex("Track_L").has_value());
    assert(mtlbHier.findNodeIndex("Track_R").has_value());
    assert(mtlbHier.findNodeIndex("Sprocket_L").has_value());
    assert(mtlbHier.findNodeIndex("Sprocket_R").has_value());
    assert(mtlbHier.findNodeIndex("Idler_L").has_value());
    assert(mtlbHier.findNodeIndex("Idler_R").has_value());
    for (int i = 0; i < 6; ++i) {
        assert(mtlbHier.findNodeIndex("Wheel_L" + std::to_string(i)).has_value());
        assert(mtlbHier.findNodeIndex("Wheel_R" + std::to_string(i)).has_value());
    }
    const auto colHullIdx = mtlbHier.findNodeIndex("COL_Hull");
    assert(mtlbAsset->nodes[*colHullIdx].isCollisionOnly());
    const auto mtlbColliders = extractAssetColliders(*mtlbAsset);
    assert(!mtlbColliders.empty());

    // 2b. Verify data-driven tracked tread heightmap baked directly from Track_L in mt_lb.glb
    const auto mtlbTread = bakeTrackedTreadHeightMap(*mtlbAsset, "Track_L");
    assert(mtlbTread.pixels.size() == BakedWheelTreadMap::kWidth * BakedWheelTreadMap::kHeight);
    assert(!mtlbTread.used_texture_fallback); // Integrated from Tex_Track_Normal
    assert(std::abs(mtlbTread.tread_width_m - 0.350f) < 0.005f);
    assert(std::abs(mtlbTread.uv_repeats_per_m - 2.29543f) < 0.01f);
    assert(std::abs(mtlbTread.loop_perimeter_m - 12.198f) < 0.05f);
    double rowSumMean = 0.0;
    std::vector<double> rowMeans(BakedWheelTreadMap::kHeight, 0.0);
    for (std::uint32_t y = 0; y < BakedWheelTreadMap::kHeight; ++y) {
        double rs = 0.0;
        for (std::uint32_t x = 0; x < BakedWheelTreadMap::kWidth; ++x) {
            rs += static_cast<double>(mtlbTread.pixels[y * BakedWheelTreadMap::kWidth + x]) / 255.0;
        }
        rowMeans[y] = rs / BakedWheelTreadMap::kWidth;
        rowSumMean += rowMeans[y];
    }
    rowSumMean /= BakedWheelTreadMap::kHeight;
    double rowVar = 0.0;
    for (double rm : rowMeans) rowVar += (rm - rowSumMean) * (rm - rowSumMean);
    const double rowStd = std::sqrt(rowVar / BakedWheelTreadMap::kHeight);
    std::cout << "[MT-LB Tread] width=" << mtlbTread.tread_width_m
              << "m tile=" << mtlbTread.circumference_m
              << "m loop=" << mtlbTread.loop_perimeter_m
              << "m uvRep=" << mtlbTread.uv_repeats_per_m
              << "/m rowStd=" << rowStd
              << " src=" << (mtlbTread.used_texture_fallback ? "albedo" : "normal") << "\n";
    assert(rowStd > 0.15); // Crisp transverse steel grouser bars
    {
        const char* chars = " .:-=+*#%@";
        auto dumpMap = [&](const char* label, const BakedWheelTreadMap& tm) {
            std::cout << "--- " << label << " (16x32) ---\n";
            for (std::uint32_t y = 0; y < BakedWheelTreadMap::kHeight; y += 16) {
                std::string row;
                for (std::uint32_t x = 0; x < BakedWheelTreadMap::kWidth; x += 4) {
                    const int ci = std::min(9, static_cast<int>(tm.pixels[y * BakedWheelTreadMap::kWidth + x]) * 10 / 256);
                    row.push_back(chars[ci]);
                }
                std::cout << row << '\n';
            }
        };
        dumpMap("MT-LB layer 2", mtlbTread);
        dumpMap("K-700 layer 1", bakeWheelTreadHeightMap(*k700Asset, "Wheel_FL")); dumpMap("Defender 90 layer 0", bakeWheelTreadHeightMap(*defAsset, "Wheel_FL"));
    }

    // 3. Flat-ground settle test (all 12 road wheels grounded, balanced compression)
    TerrainData flatTerrain{};
    flatTerrain.config.sample_count_x = 129;
    flatTerrain.config.sample_count_z = 129;
    flatTerrain.config.cell_size = 1.0f;
    flatTerrain.config.origin_x = -64.0f;
    flatTerrain.config.origin_z = -64.0f;
    flatTerrain.config.lagoon.enabled = false;
    flatTerrain.config.sand_zone.enabled = false;
    flatTerrain.heights.assign(
        static_cast<std::size_t>(flatTerrain.config.sample_count_x) *
            static_cast<std::size_t>(flatTerrain.config.sample_count_z),
        0.0f
    );
    assert(flatTerrain.isValid());

    PhysicsConfig pCfg{};
    pCfg.start_paused = false;
    auto world = PhysicsWorld::create(pCfg, err);
    assert(world.has_value());
    assert(world->createTerrainCollider(flatTerrain, err));

    const float spawnX = 0.0f;
    const float spawnZ = 0.0f;
    const float groundY = flatTerrain.sampleHeight(spawnX, spawnZ);
    auto mtlbPhys = buildVehicleSuspensionConfig(
        spec,
        *mtlbAsset,
        {spawnX, groundY + 0.35f, spawnZ}
    );
    assert(mtlbPhys.is_tracked);
    assert(std::abs(mtlbPhys.chassis.mass_kg - 11900.0f) < 1.0f);
    assert(world->createSuspendedVehicle(mtlbPhys, err));
    world->teleportVehicleTo({spawnX, groundY + 0.35f, spawnZ}, 0.0f);

    for (int i = 0; i < 180; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }

    const auto vtSettle = world->vehicleTelemetry();
    assert(vtSettle.valid);
    assert(vtSettle.is_tracked);
    assert(vtSettle.track_wheel_count == 12u);
    int groundedCount = 0;
    float minComp = 1.0f;
    float maxComp = 0.0f;
    for (std::size_t w = 0; w < 12; ++w) {
        if (vtSettle.track_wheel_contact[w]) ++groundedCount;
        minComp = std::min(minComp, vtSettle.track_wheel_compression[w]);
        maxComp = std::max(maxComp, vtSettle.track_wheel_compression[w]);
    }
    std::cout << "[MT-LB Settle] grounded=" << groundedCount << "/12"
              << " comp=[" << (minComp * 100.0f) << "%, " << (maxComp * 100.0f) << "%]"
              << " pitch=" << vtSettle.chassis_pitch_deg << "d"
              << " roll=" << vtSettle.chassis_roll_deg << "d\n";
    assert(groundedCount == 12);
    assert(minComp >= 0.20f && maxComp <= 0.65f);
    assert(std::abs(vtSettle.chassis_pitch_deg) < 5.0f);
    assert(std::abs(vtSettle.chassis_roll_deg) < 5.0f);

    const auto mtlbSpecVal = vehicleSpecForKind(VehicleKind::MtLb);
    assert(static_cast<std::uint8_t>(mtlbSpecVal.kind) == 2u);
    auto wSamples = world->wheelContactSamples();
    assert(wSamples[0].tread_profile_id == 2u);
    assert(wSamples[1].tread_profile_id == 2u);
    assert(wSamples[2].tread_profile_id == 2u);
    assert(wSamples[3].tread_profile_id == 2u);
    std::cout << "[MT-LB ProfileId] spec=" << static_cast<int>(mtlbSpecVal.kind)
              << " physCfg=" << static_cast<int>(mtlbPhys.tread_profile_id)
              << " wheelSample=" << static_cast<int>(wSamples[0].tread_profile_id) << "\n";
    // 4. Straight acceleration forward & reverse
    const auto startPos = world->chassisPosition();
    world->setSteeringTarget(0.0f);
    world->setHandBrakeTarget(0.0f);
    world->setDriveTarget(1.0f);
    for (int i = 0; i < 150; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto vtFwd = world->vehicleTelemetry();
    const auto fwdPos = world->chassisPosition();
    const float fwdDist = std::hypot(fwdPos[0] - startPos[0], fwdPos[2] - startPos[2]);
    std::cout << "[MT-LB Forward] speed=" << vtFwd.chassis_speed_mps << "m/s"
              << " dist=" << fwdDist << "m"
              << " trackVel=(" << vtFwd.track_linear_vel_mps[0] << ", " << vtFwd.track_linear_vel_mps[1] << ")"
              << " scroll=(" << vtFwd.track_scroll_dist_m[0] << ", " << vtFwd.track_scroll_dist_m[1] << ")\n";
    assert(fwdDist > 2.0f);
    assert(vtFwd.track_linear_vel_mps[0] > 0.5f && vtFwd.track_linear_vel_mps[1] > 0.5f);
    assert(vtFwd.track_scroll_dist_m[0] > 1.0f && vtFwd.track_scroll_dist_m[1] > 1.0f);
    assert(std::abs(vtFwd.track_linear_vel_mps[0] - vtFwd.track_linear_vel_mps[1]) < 0.75f);

    // Brake briefly then reverse
    world->setDriveTarget(-1.0f);
    for (int i = 0; i < 120; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const float scrollBeforeRevL = world->vehicleTelemetry().track_scroll_dist_m[0];
    const float scrollBeforeRevR = world->vehicleTelemetry().track_scroll_dist_m[1];
    world->setDriveTarget(-1.0f);
    for (int i = 0; i < 180; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto vtRev = world->vehicleTelemetry();
    std::cout << "[MT-LB Reverse] speed=" << vtRev.chassis_speed_mps << "m/s"
              << " trackVel=(" << vtRev.track_linear_vel_mps[0] << ", " << vtRev.track_linear_vel_mps[1] << ")"
              << " dScroll=(" << (vtRev.track_scroll_dist_m[0] - scrollBeforeRevL) << ", "
              << (vtRev.track_scroll_dist_m[1] - scrollBeforeRevR) << ")\n";
    assert(vtRev.track_linear_vel_mps[0] < -0.5f && vtRev.track_linear_vel_mps[1] < -0.5f);
    assert(vtRev.track_scroll_dist_m[0] < scrollBeforeRevL - 0.5f);
    assert(vtRev.track_scroll_dist_m[1] < scrollBeforeRevR - 0.5f);

    // 5. Differential / pivot steering test with A / D
    world->teleportVehicleTo({0.0f, groundY + 0.35f, 0.0f}, 0.0f);
    world->setDriveTarget(0.0f);
    world->setSteeringTarget(0.0f);
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    auto getFwdXZ = [&](const PhysicsWorld& w) -> std::array<float, 2> {
        const auto m = w.chassisWorldMatrix();
        return {-m[8], -m[10]};
    };
    const auto fwdBeforeTurn = getFwdXZ(*world);
    world->setSteeringTarget(1.0f); // Pivot turn right
    for (int i = 0; i < 120; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto fwdAfterTurn = getFwdXZ(*world);
    const float dotFwd = std::clamp(
        fwdBeforeTurn[0] * fwdAfterTurn[0] + fwdBeforeTurn[1] * fwdAfterTurn[1],
        -1.0f,
        1.0f
    );
    const auto vtTurn = world->vehicleTelemetry();
    const float yawDeltaDeg = std::acos(dotFwd) * (180.0f / 3.14159265358979323846f);
    std::cout << "[MT-LB Pivot] yawDelta=" << yawDeltaDeg << "deg"
              << " trackVel=(" << vtTurn.track_linear_vel_mps[0] << ", " << vtTurn.track_linear_vel_mps[1] << ")"
              << " ratio=(" << vtTurn.track_ratio[0] << ", " << vtTurn.track_ratio[1] << ")\n";
    assert(yawDeltaDeg > 5.0f);
    assert(std::abs(vtTurn.track_linear_vel_mps[0] - vtTurn.track_linear_vel_mps[1]) > 0.25f);

    // 6. High-centered / blocked track-spin continuity test (in L1 with full throttle)
    // Place a tall rigid step / crest or simply pin the chassis velocity in place each step
    // to simulate being high-centered on a dune with partial ground contact.
    world->teleportVehicleTo({0.0f, groundY + 0.35f, 0.0f}, 0.0f);
    world->setDriveTarget(0.0f);
    world->setSteeringTarget(0.0f);
    world->setHandBrakeTarget(0.0f);
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto blockedPos = world->chassisPosition();
    world->setDriveTarget(1.0f);
    float minTrackVelAfterSpinup = 1.0e9f;
    float maxTrackVelAfterSpinup = 0.0f;
    float minRpmAfterSpinup = 1.0e9f;
    float maxRpmAfterSpinup = 0.0f;
    int zeroCollapses = 0;
    bool wasSpinning = false;
    for (int i = 0; i < 300; ++i) {
        // Pin chassis at its settled height so road wheels keep real ground contact while blocked
        world->teleportVehicleTo({blockedPos[0], blockedPos[1], blockedPos[2]}, 0.0f);
        assert(world->stepFixed(1.0f / 60.0f));
        const auto vt = world->vehicleTelemetry();
        if (i % 15 == 0) {
            std::cout << "[MT-LB Blocked t=" << (static_cast<float>(i) / 60.0f) << "s]"
                      << " gear=" << vt.current_gear
                      << " rpm=" << vt.engine_rpm
                      << " trackVel=(" << vt.track_linear_vel_mps[0] << ", " << vt.track_linear_vel_mps[1] << ")\n";
        }
        if (i >= 60) {
            const float v = std::min(vt.track_linear_vel_mps[0], vt.track_linear_vel_mps[1]);
            minTrackVelAfterSpinup = std::min(minTrackVelAfterSpinup, v);
            maxTrackVelAfterSpinup = std::max(maxTrackVelAfterSpinup, v);
            minRpmAfterSpinup = std::min(minRpmAfterSpinup, vt.engine_rpm);
            maxRpmAfterSpinup = std::max(maxRpmAfterSpinup, vt.engine_rpm);
            if (v > 0.5f) wasSpinning = true;
            if (wasSpinning && v < 0.05f) {
                ++zeroCollapses;
                wasSpinning = false;
            }
        }
    }
    std::cout << "[MT-LB Blocked Summary] trackVel=[" << minTrackVelAfterSpinup << ", " << maxTrackVelAfterSpinup
              << "] rpm=[" << minRpmAfterSpinup << ", " << maxRpmAfterSpinup
              << "] collapses=" << zeroCollapses << "\n";
    assert(minTrackVelAfterSpinup > 0.25f);
    assert(minRpmAfterSpinup > 750.0f);
    assert(zeroCollapses == 0);

    // 7. Deep snow 1.23 m continuous L1 drive test (no 0.77 <-> 2.6 m/s surge/stall wave)
    SnowAccumulationSystem snowSys{};
    snowSys.configure(&flatTerrain, nullptr);
    snowSys.setUniformDepthForTest(1.23f, 0.0f);
    world->setSnowAccumulationSystem(&snowSys);
    world->teleportVehicleTo({0.0f, groundY + 0.35f, 0.0f}, 0.0f);
    world->setDriveTarget(0.0f);
    world->setSteeringTarget(0.0f);
    world->setHandBrakeTarget(0.0f);
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    world->setDriveTarget(1.0f);
    float minSnowSpeed = 1.0e9f;
    float maxSnowSpeed = 0.0f;
    float minSnowPlow = 1.0e9f;
    float maxSnowPlow = 0.0f;
    for (int i = 0; i < 720; ++i) { // 12 seconds of continuous driving
        assert(world->stepFixed(1.0f / 60.0f));
        const auto vt = world->vehicleTelemetry();
        if (i % 60 == 0) {
            std::cout << "[MT-LB Snow t=" << (static_cast<float>(i) / 60.0f) << "s]"
                      << " gear=" << vt.current_gear
                      << " v=" << vt.chassis_speed_mps << "m/s"
                      << " rpm=" << vt.engine_rpm
                      << " belly=" << (vt.force_budget.belly_drag_n * 0.001f) << "kN"
                      << " plow=" << (vt.force_budget.plow_drag_n * 0.001f) << "kN\n";
        }
        if (i >= 180) { // after settling into snow (t >= 3s)
            minSnowSpeed = std::min(minSnowSpeed, vt.chassis_speed_mps);
            maxSnowSpeed = std::max(maxSnowSpeed, vt.chassis_speed_mps);
            minSnowPlow = std::min(minSnowPlow, vt.force_budget.plow_drag_n * 0.001f);
            maxSnowPlow = std::max(maxSnowPlow, vt.force_budget.plow_drag_n * 0.001f);
        }
    }
    std::cout << "[MT-LB Snow Summary] v=[" << minSnowSpeed << ", " << maxSnowSpeed
              << "]m/s plow=[" << minSnowPlow << ", " << maxSnowPlow << "]kN\n";
    assert(minSnowSpeed > 1.2f);
    assert((maxSnowSpeed - minSnowSpeed) < 0.75f);
    world->setSnowAccumulationSystem(nullptr);

    // 7b. Lagoon ice: 55 cm thick ice supports MT-LB driving on from shore (no breakthrough, no freeze-in)
    {
        WaterLagoonConfig safeIceLagoon{};
        safeIceLagoon.enabled = true;
        safeIceLagoon.center_x = 0.0f;
        safeIceLagoon.center_z = -14.0f;
        safeIceLagoon.radius_m = 14.0f;
        safeIceLagoon.water_level_y = -0.25f;
        safeIceLagoon.world_min_x = -20.0f;
        safeIceLagoon.world_min_z = -30.0f;
        safeIceLagoon.world_size_x = 40.0f;
        safeIceLagoon.world_size_z = 40.0f;
        TerrainData pondTerrain{};
        pondTerrain.config.sample_count_x = 129;
        pondTerrain.config.sample_count_z = 129;
        pondTerrain.config.cell_size = 1.0f;
        pondTerrain.config.origin_x = -64.0f;
        pondTerrain.config.origin_z = -64.0f;
        pondTerrain.config.lagoon.enabled = false;
        pondTerrain.config.sand_zone.enabled = false;
        pondTerrain.heights.assign(129u * 129u, 0.0f);
        for (std::uint32_t iz = 0; iz < 129; ++iz) {
            for (std::uint32_t ix = 0; ix < 129; ++ix) {
                const float x = pondTerrain.gridToWorldX(ix);
                const float z = pondTerrain.gridToWorldZ(iz);
                const float d = std::hypot(x - safeIceLagoon.center_x, z - safeIceLagoon.center_z);
                if (d < safeIceLagoon.radius_m) {
                    const float t = std::clamp(1.0f - d / safeIceLagoon.radius_m, 0.0f, 1.0f);
                    pondTerrain.heights[static_cast<std::size_t>(iz) * 129u + ix] = -1.50f * t * t;
                }
            }
        }
        LagoonIceSystem safeIceSys{};
        safeIceSys.configure(safeIceLagoon, &pondTerrain);
        safeIceSys.setUniformThickness(0.55f);
        auto pondWorld = PhysicsWorld::create(pCfg, err);
        assert(pondWorld.has_value());
        assert(pondWorld->createTerrainCollider(pondTerrain, err));
        WaterPhysicsConfig pwp{};
        pwp.enabled = true;
        pwp.water_level_y = safeIceLagoon.water_level_y;
        pwp.world_min_x = safeIceLagoon.world_min_x;
        pwp.world_min_z = safeIceLagoon.world_min_z;
        pwp.world_size_x = safeIceLagoon.world_size_x;
        pwp.world_size_z = safeIceLagoon.world_size_z;
        pondWorld->setWaterPhysicsConfig(pwp);
        pondWorld->setLagoonIceSystem(&safeIceSys);
        assert(pondWorld->createSuspendedVehicle(mtlbPhys, err));
        // Spawn on dry shore facing the pond (-Z), drive smoothly onto 55 cm solid ice
        pondWorld->teleportVehicleTo({0.0f, pondTerrain.sampleHeight(0.0f, 3.0f) + 0.35f, 3.0f}, 0.0f);
        pondWorld->setDriveTarget(0.0f);
        pondWorld->setSteeringTarget(0.0f);
        for (int i = 0; i < 60; ++i) assert(pondWorld->stepFixed(1.0f / 60.0f));
        pondWorld->setDriveTarget(0.65f);
        bool anyBreak = false;
        float maxEnt = 0.0f;
        for (int i = 0; i < 360; ++i) {
            assert(pondWorld->stepFixed(1.0f / 60.0f));
            const auto pos = pondWorld->chassisPosition();
            safeIceSys.updateDiagnostics(pos[0], pos[2], 11900.0f, pondWorld->iceEntrapment());
            if (!anyBreak && safeIceSys.diagnostics().state == LagoonIceState::Breaking) {
                anyBreak = true;
                const auto vt = pondWorld->vehicleTelemetry();
                std::cout << "[MT-LB SafeIce55 BREAK at i=" << i << "]"
                          << " pos=(" << pos[0] << "," << pos[1] << "," << pos[2] << ")"
                          << " pitch=" << vt.chassis_pitch_deg
                          << " under=" << (safeIceSys.diagnostics().under_vehicle_thickness_m * 100.0f) << "cm"
                          << " cap=" << safeIceSys.diagnostics().under_vehicle_capacity_kg << "kg"
                          << " ent=" << pondWorld->iceEntrapment()
                          << " chunks=" << safeIceSys.activeChunkCount() << "\n";
            }
            maxEnt = std::max(maxEnt, pondWorld->iceEntrapment());
            if (pos[2] <= -14.0f) {
                break; // Stop right at pond center on 55 cm deep ice
            }
        }
        const auto onIcePos = pondWorld->chassisPosition();
        const auto onIceSample = safeIceSys.sampleAt(onIcePos[0], onIcePos[2]);
        std::cout << "[MT-LB SafeIce55] posZ=" << onIcePos[2]
                  << " under=" << (onIceSample.thickness_m * 100.0f) << "cm"
                  << " cap=" << onIceSample.capacity_kg << "kg"
                  << " broke=" << anyBreak << " maxEnt=" << maxEnt << "\n";
        assert(onIcePos[2] < -4.0f); // Actually drove out onto the pond ice
        assert(!anyBreak);
        assert(maxEnt < 0.05f);
        assert(onIceSample.intact_mask > 0.5f);
        assert(onIceSample.supportsLoadKg(11900.0f));

        // Drive forward (L1) and reverse (R1) on 60 cm flat ice: verify no pitch see-saw / airborne rear
        safeIceSys.setUniformThickness(0.60f);
        pondWorld->teleportVehicleTo({0.0f, safeIceLagoon.water_level_y + 0.35f, -14.0f}, 0.0f);
        pondWorld->setDriveTarget(0.0f);
        for (int i = 0; i < 60; ++i) assert(pondWorld->stepFixed(1.0f / 60.0f));
        float minIcePitch = 0.0f;
        float maxIcePitch = 0.0f;
        float minPitchZ = 0.0f;
        float maxPitchZ = 0.0f;
        int minGroundedIce = 12;
        pondWorld->setDriveTarget(1.0f);
        for (int i = 0; i < 150; ++i) {
            assert(pondWorld->stepFixed(1.0f / 60.0f));
            const auto vt = pondWorld->vehicleTelemetry();
            const auto pp = pondWorld->chassisPosition();
            if (vt.chassis_pitch_deg < minIcePitch) { minIcePitch = vt.chassis_pitch_deg; minPitchZ = pp[2]; }
            if (vt.chassis_pitch_deg > maxIcePitch) { maxIcePitch = vt.chassis_pitch_deg; maxPitchZ = pp[2]; }
            int g = 0;
            for (std::size_t wi = 0; wi < 12; ++wi) if (vt.track_wheel_contact[wi]) ++g;
            minGroundedIce = std::min(minGroundedIce, g);
        }
        pondWorld->setDriveTarget(-1.0f);
        for (int i = 0; i < 210; ++i) {
            assert(pondWorld->stepFixed(1.0f / 60.0f));
            const auto vt = pondWorld->vehicleTelemetry();
            const auto pp = pondWorld->chassisPosition();
            if (vt.chassis_pitch_deg < minIcePitch) { minIcePitch = vt.chassis_pitch_deg; minPitchZ = pp[2]; }
            if (vt.chassis_pitch_deg > maxIcePitch) { maxIcePitch = vt.chassis_pitch_deg; maxPitchZ = pp[2]; }
            int g = 0;
            for (std::size_t wi = 0; wi < 12; ++wi) if (vt.track_wheel_contact[wi]) ++g;
            minGroundedIce = std::min(minGroundedIce, g);
        }
        std::cout << "[MT-LB IcePitch60] pitch=[" << minIcePitch << "d@z=" << minPitchZ
                  << ", " << maxIcePitch << "d@z=" << maxPitchZ
                  << "] minGrounded=" << minGroundedIce << "/12\n";
        assert(minIcePitch > -4.0f && maxIcePitch < 4.5f);
        assert(minGroundedIce >= 10);

        // Thin ice (<= 25 cm) MUST break through under MT-LB
        safeIceSys.setUniformThickness(0.25f);
        assert(!safeIceSys.sampleAt(onIcePos[0], onIcePos[2]).supportsLoadKg(11900.0f));
        bool brokeThin = safeIceSys.fractureDisc(onIcePos[0], onIcePos[2], 1.45f, 0.0f, -1.0f, 1.5f, 11900.0f);
        assert(brokeThin);
        assert(safeIceSys.activeChunkCount() > 0u);
    }

    // 7c. Lagoon ice bearing capacity & 100% freeze-in immobilization for MT-LB
    WaterLagoonConfig iceLagoon{};
    iceLagoon.enabled = true;
    iceLagoon.center_x = 0.0f;
    iceLagoon.center_z = 0.0f;
    iceLagoon.radius_m = 20.0f;
    iceLagoon.water_level_y = 0.80f; // Submerged hull/tracks over flatTerrain (y = 0.0)
    iceLagoon.world_min_x = -25.0f;
    iceLagoon.world_min_z = -25.0f;
    iceLagoon.world_size_x = 50.0f;
    iceLagoon.world_size_z = 50.0f;
    LagoonIceSystem iceSys{};
    iceSys.configure(iceLagoon, &flatTerrain);
    iceSys.setUniformThickness(0.50f);
    const auto thickIceSample = iceSys.sampleAt(0.0f, 0.0f);
    assert(thickIceSample.in_domain);
    assert(thickIceSample.capacity_kg >= 11900.0f);
    assert(thickIceSample.supportsLoadKg(11900.0f));
    std::cout << "[MT-LB ThickIce] h=" << (thickIceSample.thickness_m * 100.0f)
              << "cm cap=" << thickIceSample.capacity_kg << "kg supports=true\n";

    WaterPhysicsConfig wpCfg{};
    wpCfg.enabled = true;
    wpCfg.water_level_y = iceLagoon.water_level_y;
    wpCfg.world_min_x = iceLagoon.world_min_x;
    wpCfg.world_min_z = iceLagoon.world_min_z;
    wpCfg.world_size_x = iceLagoon.world_size_x;
    wpCfg.world_size_z = iceLagoon.world_size_z;
    world->setWaterPhysicsConfig(wpCfg);
    world->setLagoonIceSystem(&iceSys);
    world->teleportVehicleTo({0.0f, groundY + 0.35f, 0.0f}, 0.0f);
    world->setDriveTarget(0.0f);
    world->setSteeringTarget(0.0f);
    world->setHandBrakeTarget(0.0f);
    for (int i = 0; i < 120; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto frozenAnchorPos = world->chassisPosition();
    assert(world->iceEntrapment() >= 0.99f);
    // Attempt full reverse R1 then full forward L1 while 100% frozen in ice
    world->setDriveTarget(-1.0f);
    for (int i = 0; i < 120; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto afterRevPos = world->chassisPosition();
    world->setDriveTarget(1.0f);
    for (int i = 0; i < 120; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto afterFwdPos = world->chassisPosition();
    const float revDisp = std::hypot(afterRevPos[0] - frozenAnchorPos[0], afterRevPos[2] - frozenAnchorPos[2]);
    const float fwdDisp = std::hypot(afterFwdPos[0] - frozenAnchorPos[0], afterFwdPos[2] - frozenAnchorPos[2]);
    std::cout << "[MT-LB FrozenLock] ent=" << world->iceEntrapment()
              << " revDisp=" << revDisp << "m fwdDisp=" << fwdDisp << "m\n";
    assert(world->iceEntrapment() >= 0.99f);
    assert(revDisp < 0.05f && fwdDisp < 0.05f);
    world->setLagoonIceSystem(nullptr);
    wpCfg.enabled = false;
    world->setWaterPhysicsConfig(wpCfg);

    // 7b. Phase 1A regression: recoverVehicleInPlace() resets MT-LB attitude, both tracks, and all 12 road wheels
    world->teleportVehicleTo({0.0f, groundY + 0.55f, 0.0f}, 0.0f);
    world->setDriveTarget(1.0f);
    world->setHandBrakeTarget(0.0f);
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    world->setChassisRotationEulerForTest(0.25f, 0.45f, 1.20f);
    world->recoverVehicleInPlace();
    const auto recMtlb = world->vehicleTelemetry();
    assert(std::abs(recMtlb.chassis_pitch_deg) < 2.0f);
    assert(std::abs(recMtlb.chassis_roll_deg) < 2.0f);
    assert(std::abs(recMtlb.track_linear_vel_mps[0]) < 1e-4f);
    assert(std::abs(recMtlb.track_linear_vel_mps[1]) < 1e-4f);
    for (int i = 0; i < 4; ++i) {
        assert(std::abs(recMtlb.wheels[static_cast<std::size_t>(i)].angular_velocity_rad_s) < 1e-4f);
    }
    world->setDriveTarget(0.0f);
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto settledMtlb = world->vehicleTelemetry();
    assert(std::isfinite(settledMtlb.chassis_speed_mps) && std::abs(settledMtlb.chassis_roll_deg) < 6.0f);

    // 8. Runtime switch cycle: Defender 90 -> K-700 -> MT-LB -> Defender 90
    auto defPhys = buildVehicleSuspensionConfig(defender90Spec(), *defAsset, {0.0f, groundY + 0.6f, 0.0f});
    auto k700Phys = buildVehicleSuspensionConfig(kirovetsK700Spec(), *k700Asset, {0.0f, groundY + 0.8f, 0.0f});
    assert(world->createSuspendedVehicle(defPhys, err));
    assert(!world->vehicleTelemetry().is_tracked);
    assert(world->createSuspendedVehicle(k700Phys, err));
    assert(world->vehicleTelemetry().is_articulated);
    assert(!world->vehicleTelemetry().is_tracked);
    assert(world->createSuspendedVehicle(mtlbPhys, err));
    assert(world->vehicleTelemetry().is_tracked);
    assert(!world->vehicleTelemetry().is_articulated);
    assert(world->isFourWheelDrive());
    assert(world->isDiffLocksEnabled());
    world->toggleFourWheelDrive();
    world->setFourWheelDrive(false);
    world->toggleDiffLocks();
    world->setDiffLocks(false);
    assert(world->isFourWheelDrive());
    assert(world->isDiffLocksEnabled());
    assert(world->drivetrainState().four_wheel_drive);
    assert(world->drivetrainState().diff_locks_enabled);
    assert(world->createSuspendedVehicle(defPhys, err));
    assert(!world->vehicleTelemetry().is_tracked);
    assert(!world->vehicleTelemetry().is_articulated);
    world->setFourWheelDrive(false);
    world->setDiffLocks(false);
    assert(!world->isFourWheelDrive());
    assert(!world->isDiffLocksEnabled());

    std::cout << "Vehicle.MtLb PASSED\n";
    return 0;
}
