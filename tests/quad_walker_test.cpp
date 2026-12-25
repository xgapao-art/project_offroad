#include "physics/PhysicsWorld.hpp"
#include "physics/QuadWalkerController.hpp"
#include "vehicle/VehicleSpec.hpp"
#include "world/TerrainData.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <string>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #expr "\n"; \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

constexpr std::array<float, 16> kIdentity{
    1.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 1.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 1.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 1.0f
};

void testRestPoseIkZeroDeltaAndXStance() {
    offroad::physics::QuadWalkerController controller;
    controller.reset(kIdentity);
    const auto& geom = controller.geometry();
    const auto mats = controller.computeLegWorldMatrices(kIdentity);

    for (std::size_t i = 0; i < 4; ++i) {
        const auto& leg = controller.legs()[i];
        CHECK(std::abs(leg.ik.hip_abduction_rad) < 1.0e-3f);
        CHECK(std::abs(leg.ik.upper_delta_rad) < 1.0e-3f);
        CHECK(std::abs(leg.ik.lower_delta_rad) < 1.0e-3f);
        CHECK(!leg.ik.clamped);

        // Verify ankle height is exactly ankle_to_sole_m above ground (Y=0).
        const float ankleY = mats[i].foot[13];
        CHECK(std::abs(ankleY - geom.ankle_to_sole_m) < 0.01f);

        // Verify X-stance knee direction relative to hip.
        const float hipZ = mats[i].hip[14];
        const float kneeZ = mats[i].lower[14];
        if (i < 2) {
            CHECK(kneeZ < hipZ - 0.5f); // front knees bend forward (-Z)
        } else {
            CHECK(kneeZ > hipZ + 0.5f); // rear knees bend backward (+Z)
        }
    }
}

void testDiagonalTrotGaitAndSwingArc() {
    offroad::physics::QuadWalkerController controller;
    controller.reset(kIdentity);

    auto flatGround = [](const std::array<float, 3>& origin,
                         const std::array<float, 3>& dirAndLen) -> offroad::physics::QuadWalkerRaycastHit {
        offroad::physics::QuadWalkerRaycastHit hit{};
        if (dirAndLen[1] < -0.01f) {
            const float t = (0.0f - origin[1]) / dirAndLen[1];
            if (t >= 0.0f && t <= 1.0f) {
                hit.hit = true;
                hit.position = {origin[0], 0.0f, origin[2]};
                hit.normal = {0.0f, 1.0f, 0.0f};
                hit.distance_m = t * std::abs(dirAndLen[1]);
            }
        }
        return hit;
    };

    offroad::physics::QuadWalkerStepInput in{};
    in.chassis_world_matrix = kIdentity;
    in.linear_velocity_world = {0.0f, 0.0f, -2.5f};
    in.drive_input = 0.75f;
    in.dt = 1.0f / 60.0f;

    bool sawSwingLift = false;
    bool sawDiagonalPairSplit = false;
    for (int step = 0; step < 60; ++step) {
        const auto out = controller.step(in, flatGround);
        CHECK(out.grounded_leg_count == 4);
        CHECK(out.drive_force_world[2] < 0.0f); // forward is -Z
        const auto& legs = controller.legs();
        if (legs[0].swinging && legs[3].swinging && !legs[1].swinging && !legs[2].swinging) {
            sawDiagonalPairSplit = true;
        }
        for (std::size_t i = 0; i < 4; ++i) {
            if (legs[i].swinging && legs[i].foot_world_sole[1] > 0.12f) {
                sawSwingLift = true;
            }
        }
    }
    CHECK(sawDiagonalPairSplit);
    CHECK(sawSwingLift);
}

void testPhysicsWorldWalkerStabilityAndDrive() {
    offroad::physics::PhysicsConfig pCfg{};
    pCfg.start_paused = false;
    std::string err;
    auto world = offroad::physics::PhysicsWorld::create(pCfg, err);
    CHECK(world.has_value());

    offroad::world::TerrainData terrain{};
    terrain.config.sample_count_x = 65;
    terrain.config.sample_count_z = 65;
    terrain.config.cell_size = 2.0f;
    terrain.config.origin_x = -64.0f;
    terrain.config.origin_z = -64.0f;
    terrain.heights.assign(
        static_cast<std::size_t>(terrain.config.sample_count_x) *
            static_cast<std::size_t>(terrain.config.sample_count_z),
        0.0f
    );
    CHECK(world->createTerrainCollider(terrain, err));

    const auto spec = offroad::vehicle::quadWalkerSpec();
    offroad::physics::VehicleSuspensionConfig vCfg{};
    vCfg.is_walker = true;
    vCfg.chassis.mass_kg = spec.mass_kg;
    vCfg.chassis.half_extents = spec.chassis_half_extents;
    vCfg.chassis.center_offset_y = spec.chassis_center_offset_y;
    vCfg.chassis.com_offset_y = spec.com_offset_y;
    vCfg.chassis.initial_position = {0.0f, 0.05f, 0.0f};
    CHECK(world->createSuspendedVehicle(vCfg, err));
    CHECK(world->isWalkerVehicle());

    // Settle under gravity for 1.5 seconds.
    for (int i = 0; i < 90; ++i) {
        CHECK(world->stepFixed(1.0f / 60.0f));
    }
    const auto idlePos = world->chassisPosition();
    CHECK(std::abs(idlePos[1]) < 0.25f); // stays close to groundY=0 (belly ~1.20 m, center ~1.70 m)

    const auto idleTelem = world->vehicleTelemetry();
    CHECK(idleTelem.valid);
    CHECK(idleTelem.wheels[0].has_contact && idleTelem.wheels[1].has_contact &&
          idleTelem.wheels[2].has_contact && idleTelem.wheels[3].has_contact);

    // Drive forward for 2.0 seconds.
    world->setDriveTarget(1.0f);
    for (int i = 0; i < 120; ++i) {
        CHECK(world->stepFixed(1.0f / 60.0f));
    }
    const auto drivenPos = world->chassisPosition();
    CHECK(drivenPos[2] < -2.0f); // moved forward along -Z
    CHECK(std::abs(drivenPos[1]) < 0.35f);
}

void testFootprintsAndWaterImpulses() {
    offroad::physics::PhysicsConfig pCfg{};
    pCfg.start_paused = false;
    std::string err;
    auto world = offroad::physics::PhysicsWorld::create(pCfg, err);
    CHECK(world.has_value());

    offroad::world::TerrainData terrain{};
    terrain.config.sample_count_x = 65;
    terrain.config.sample_count_z = 65;
    terrain.config.cell_size = 2.0f;
    terrain.config.origin_x = -64.0f;
    terrain.config.origin_z = -64.0f;
    terrain.heights.assign(
        static_cast<std::size_t>(terrain.config.sample_count_x) *
            static_cast<std::size_t>(terrain.config.sample_count_z),
        0.0f
    );
    CHECK(world->createTerrainCollider(terrain, err));

    offroad::world::TireTrackSystem tracks;
    world->setTireTrackSystem(&tracks);

    offroad::physics::WaterPhysicsConfig waterCfg{};
    waterCfg.enabled = true;
    waterCfg.water_level_y = 0.20f; // shallow standing water across flat terrain
    waterCfg.world_min_x = -40.0f;
    waterCfg.world_min_z = -40.0f;
    waterCfg.world_size_x = 80.0f;
    waterCfg.world_size_z = 80.0f;
    world->setWaterPhysicsConfig(waterCfg);

    const auto spec = offroad::vehicle::quadWalkerSpec();
    offroad::physics::VehicleSuspensionConfig vCfg{};
    vCfg.is_walker = true;
    vCfg.chassis.mass_kg = spec.mass_kg;
    vCfg.chassis.half_extents = spec.chassis_half_extents;
    vCfg.chassis.center_offset_y = spec.chassis_center_offset_y;
    vCfg.chassis.com_offset_y = spec.com_offset_y;
    vCfg.chassis.initial_position = {0.0f, 0.05f, 0.0f};
    CHECK(world->createSuspendedVehicle(vCfg, err));

    // Settle while standing completely still: zero foot events and zero stamped footprints.
    for (int i = 0; i < 60; ++i) {
        CHECK(world->stepFixed(1.0f / 60.0f));
    }
    const auto idleEvents = world->consumeWalkerFootEvents();
    CHECK(idleEvents.empty());
    CHECK(tracks.pendingSegments().empty());

    // Walk forward for 2.0 seconds: must emit touchdown/liftoff events, footprints, and water ripples.
    world->setDriveTarget(1.0f);
    bool sawTouchdown = false;
    bool sawLiftoff = false;
    bool sawWaterSubmersion = false;
    bool sawFootprintDepth = false;
    float maxStanceDriftM = 0.0f;
    float maxCruiseIkPct = 0.0f;
    float minDirtTouchdownComp = 1.0f;
    for (int i = 0; i < 120; ++i) {
        CHECK(world->stepFixed(1.0f / 60.0f));
        const auto evs = world->consumeWalkerFootEvents();
        const auto wd = world->walkerDiagnostics();
        for (std::size_t li = 0; li < 4; ++li) {
            if (!wd.legs[li].swinging && wd.legs[li].grounded) {
                maxStanceDriftM = std::max(maxStanceDriftM, wd.legs[li].anchor_drift_m);
            }
            if (i >= 30) {
                maxCruiseIkPct = std::max(maxCruiseIkPct, wd.legs[li].ik_reach_pct);
            }
        }
        for (const auto& ev : evs) {
            if (ev.is_touchdown) {
                sawTouchdown = true;
                CHECK(std::abs(ev.foot_forward_xz[1] + 1.0f) < 0.25f);
                CHECK(ev.foot_sole_world[2] < 5.0f);
                if (wd.legs[ev.leg_index].last_compaction > 0.0f) {
                    minDirtTouchdownComp = std::min(minDirtTouchdownComp, wd.legs[ev.leg_index].last_compaction);
                }
            }
            if (ev.is_liftoff) {
                sawLiftoff = true;
            }
        }
        const auto ws = world->waterInteractionSample();
        if (ws.valid) {
            for (std::size_t li = 0; li < 4; ++li) {
                if (ws.wheels[li].submersion > 0.1f && ws.wheels[li].speed_mps > 0.1f) {
                    sawWaterSubmersion = true;
                }
            }
        }
    }
    CHECK(sawTouchdown);
    CHECK(sawLiftoff);
    CHECK(sawWaterSubmersion);
    CHECK(maxStanceDriftM < 0.05f);
    CHECK(maxCruiseIkPct < 92.0f);
    CHECK(minDirtTouchdownComp >= 0.70f);
    std::cout << "[QuadWalker] maxDrift=" << maxStanceDriftM
              << "m maxCruiseIK=" << maxCruiseIkPct
              << "% minDirtComp=" << minDirtTouchdownComp << "\n";

    const auto segs = tracks.consumePendingSegments();
    CHECK(!segs.empty());
    for (const auto& s : segs) {
        if (tracks.sampleRutDepth(0.5f * (s.start_pos[0] + s.end_pos[0]),
                                  0.5f * (s.start_pos[2] + s.end_pos[2])) > 0.0f) {
            sawFootprintDepth = true;
            break;
        }
    }
    CHECK(sawFootprintDepth);
}

void testDirtAccumulationAndWashOff() {
    offroad::physics::QuadWalkerController controller;
    controller.reset(kIdentity);

    // 1. Standing completely still on dry dirt: zero buildup.
    offroad::physics::QuadWalkerDirtInput idleIn{};
    idleIn.dt = 1.0f / 60.0f;
    idleIn.horiz_speed_mps = 0.0f;
    for (int i = 0; i < 60; ++i) {
        controller.updateDirt(idleIn);
    }
    const auto& afterIdle = controller.dirtState();
    CHECK(afterIdle.legs[0][3].dirt == 0.0f);
    CHECK(afterIdle.chassis.dirt == 0.0f);

    // 2. Walking forward on dirt (~8 s for realistic slower buildup): feet > lower > upper > hip, lower belly > upper hull/roof.
    offroad::physics::QuadWalkerDirtInput walkIn{};
    walkIn.dt = 1.0f / 60.0f;
    walkIn.horiz_speed_mps = 3.2f;
    for (int i = 0; i < 480; ++i) {
        walkIn.touchdown_event.fill((i % 30) == 0);
        controller.updateDirt(walkIn);
    }
    const auto& afterWalk = controller.dirtState();
    CHECK(afterWalk.legs[0][3].dirt > 0.5f);
    CHECK(afterWalk.legs[0][3].dirt > afterWalk.legs[0][2].dirt);
    CHECK(afterWalk.legs[0][2].dirt > afterWalk.legs[0][1].dirt);
    CHECK(afterWalk.legs[0][1].dirt > afterWalk.legs[0][0].dirt);
    CHECK(afterWalk.chassis_lower.dirt > afterWalk.chassis_upper.dirt);
    CHECK(afterWalk.chassis_upper.dirt > 0.0f);
    CHECK(afterWalk.legs[0][3].dirt > afterWalk.chassis_upper.dirt * 4.0f);

    // 3. Belly-deep wading: feet/lower & belly wash cleanly while upper-hull dirt stays mostly intact.
    const float footDirtBefore = afterWalk.legs[0][3].dirt;
    const float bellyDirtBefore = afterWalk.chassis_lower.dirt;
    const float upperDirtBefore = afterWalk.chassis_upper.dirt;
    offroad::physics::QuadWalkerDirtInput waterIn{};
    waterIn.dt = 1.0f / 60.0f;
    waterIn.horiz_speed_mps = 1.5f;
    waterIn.water_submersion_m.fill(0.45f);
    waterIn.chassis_belly_submersion_m = 0.25f;
    waterIn.chassis_upper_submersion_m = 0.0f;
    for (int i = 0; i < 45; ++i) {
        controller.updateDirt(waterIn);
    }
    const auto& afterWash = controller.dirtState();
    CHECK(afterWash.legs[0][3].dirt < footDirtBefore * 0.4f);
    CHECK(afterWash.chassis_lower.dirt < bellyDirtBefore * 0.2f);
    CHECK(afterWash.chassis_upper.dirt >= upperDirtBefore * 0.95f);
    // 4. Shallow ankle-deep dip (0.15 m) washes foot and sets low waterline without wiping lower leg scalar.
    CHECK(afterWash.legs[0][3].wetness > 0.5f);
    offroad::physics::QuadWalkerController shallow;
    shallow.reset(kIdentity);
    for (int i = 0; i < 480; ++i) {
        walkIn.touchdown_event.fill((i % 30) == 0);
        shallow.updateDirt(walkIn);
    }
    const float shFootBefore = shallow.dirtState().legs[0][3].dirt;
    const float shLowerBefore = shallow.dirtState().legs[0][2].dirt;
    offroad::physics::QuadWalkerDirtInput ankleIn{};
    ankleIn.dt = 1.0f / 60.0f;
    ankleIn.horiz_speed_mps = 1.0f;
    ankleIn.water_submersion_m.fill(0.15f);
    for (int i = 0; i < 90; ++i) {
        shallow.updateDirt(ankleIn);
    }
    const auto& afterAnkle = shallow.dirtState();
    CHECK(afterAnkle.legs[0][3].dirt < shFootBefore * 0.4f);
    CHECK(afterAnkle.legs[0][2].dirt >= shLowerBefore * 0.95f); // upper shin stays dirty
    CHECK(afterAnkle.leg_unwashed_dirt[0] >= shFootBefore * 0.95f); // above-waterline dirt preserved
    CHECK(afterAnkle.leg_washed_height_m[0] >= 0.14f && afterAnkle.leg_washed_height_m[0] <= 0.16f);

    // 5. Exiting water onto dry land: wash is permanent (old dirt does NOT snap back as leg dries).
    const float washedFootDirt = afterAnkle.legs[0][3].dirt;
    offroad::physics::QuadWalkerDirtInput dryExitIn{};
    dryExitIn.dt = 1.0f / 60.0f;
    dryExitIn.horiz_speed_mps = 1.5f;
    for (int i = 0; i < 180; ++i) { // 3.0 s of dry walking (6 touchdowns)
        dryExitIn.touchdown_event.fill((i % 30) == 0);
        shallow.updateDirt(dryExitIn);
    }
    const auto& afterDryExit = shallow.dirtState();
    CHECK(afterDryExit.leg_washed_height_m[0] >= 0.14f); // waterline does NOT shrink to uncover old dirt
    CHECK(afterDryExit.legs[0][3].dirt > washedFootDirt); // gradual fresh re-soiling only
    CHECK(afterDryExit.legs[0][3].dirt < shFootBefore * 0.65f); // old dirt did NOT snap back
    CHECK(afterDryExit.legs[0][3].wetness > 0.20f && afterDryExit.legs[0][3].wetness < 0.60f); // moving dry bonus matches VehicleSurfaceCoatSystem
    // After ~25 s parked on dry land (10 C default, 0.04/s baseline), wetness dries out while washed zone stays clean.
    offroad::physics::QuadWalkerDirtInput idleDryIn{};
    idleDryIn.dt = 1.0f / 60.0f;
    idleDryIn.horiz_speed_mps = 0.0f;
    for (int i = 0; i < 1500; ++i) {
        shallow.updateDirt(idleDryIn);
    }
    const auto& afterLongDry = shallow.dirtState();
    CHECK(afterLongDry.legs[0][3].wetness < 0.05f);
    CHECK(afterLongDry.legs[0][3].dirt < shFootBefore * 0.65f);

    // 5b. Temperature-scaled idle drying matches VehicleSurfaceCoatSystem (0.04/s at 10 C; faster at 25 C).
    auto runIdleDry = [&](float airTempC, float seconds) {
        offroad::physics::QuadWalkerController c;
        c.reset(kIdentity);
        offroad::physics::QuadWalkerDirtInput wetIn{};
        wetIn.dt = 1.0f / 60.0f;
        wetIn.water_submersion_m.fill(0.45f);
        wetIn.chassis_belly_submersion_m = 0.25f;
        for (int i = 0; i < 60; ++i) {
            c.updateDirt(wetIn);
        }
        offroad::physics::QuadWalkerDirtInput dryIn{};
        dryIn.dt = 1.0f / 60.0f;
        dryIn.air_temperature_c = airTempC;
        const int steps = static_cast<int>(seconds * 60.0f);
        for (int i = 0; i < steps; ++i) {
            c.updateDirt(dryIn);
        }
        return c.dirtState();
    };
    const auto dryAt10C = runIdleDry(10.0f, 5.0f);
    const auto dryAt25C = runIdleDry(25.0f, 5.0f);
    CHECK(std::abs(dryAt10C.legs[0][3].wetness - 0.80f) < 0.02f); // 1.0 - 0.04 * 5.0
    CHECK(std::abs(dryAt10C.chassis_lower.wetness - 0.80f) < 0.02f);
    CHECK(dryAt25C.legs[0][3].wetness < dryAt10C.legs[0][3].wetness - 0.20f);

    // 6. Bent-leg waterline mapping: shallow dip stays 0.15 m, while 1.00 m lagoon water on a
    //    bent/crouched leg maps past the knee (1.119 m) onto upper (>1.25 m) and washes upper cleanly.
    const float shallowMapped = offroad::physics::QuadWalkerController::computeBentLegWaterlineHeightM(
        -0.25f, -0.40f, 0.58f, 0.94f, 1.5f
    );
    CHECK(shallowMapped >= 0.14f && shallowMapped <= 0.16f);
    const float bentDeepMapped = offroad::physics::QuadWalkerController::computeBentLegWaterlineHeightM(
        -0.25f, -1.25f, -0.35f, 0.02f, 1.5f
    );
    CHECK(bentDeepMapped >= 1.28f && bentDeepMapped <= 1.72f);

    offroad::physics::QuadWalkerController deep;
    deep.reset(kIdentity);
    for (int i = 0; i < 480; ++i) {
        walkIn.touchdown_event.fill((i % 30) == 0);
        deep.updateDirt(walkIn);
    }
    const float deepUpperBefore = deep.dirtState().legs[0][1].dirt;
    const float deepUnwashedBefore = deep.dirtState().leg_unwashed_dirt[0];
    offroad::physics::QuadWalkerDirtInput deepIn{};
    deepIn.dt = 1.0f / 60.0f;
    deepIn.horiz_speed_mps = 1.5f;
    deepIn.water_submersion_m.fill(bentDeepMapped);
    for (int i = 0; i < 120; ++i) { // 2.0 s bent-leg deep lagoon wade
        deep.updateDirt(deepIn);
    }
    const auto& afterDeep = deep.dirtState();
    CHECK(afterDeep.leg_washed_height_m[0] >= 1.28f && afterDeep.leg_washed_height_m[0] <= 1.72f);
    CHECK(afterDeep.legs[0][1].dirt < deepUpperBefore * 0.35f);
    CHECK(afterDeep.leg_unwashed_dirt[0] < deepUnwashedBefore * 0.35f);
}

} // namespace

int main() {
    testRestPoseIkZeroDeltaAndXStance();
    testDiagonalTrotGaitAndSwingArc();
    testPhysicsWorldWalkerStabilityAndDrive();
    testFootprintsAndWaterImpulses();
    testDirtAccumulationAndWashOff();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All QuadWalker tests passed.\n";
    return 0;
}
