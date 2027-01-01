#include "physics/PhysicsWorld.hpp"
#include "physics/QuadWalkerController.hpp"
#include "vehicle/VehicleSpec.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainData.hpp"
#include "world/TireTrackSystem.hpp"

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

void testCompositeMassAndVmcDynamics() {
    offroad::physics::QuadWalkerController controller;
    controller.reset(kIdentity);

    // 1. Composite mass sums accurately to 2400 kg and shifting a leg shifts CoM & inertia.
    const auto restMats = controller.computeLegWorldMatrices(kIdentity);
    const auto mRest = offroad::physics::QuadWalkerController::computeCompositeMassProperties(kIdentity, restMats);
    CHECK(std::abs(mRest.total_mass_kg - 2400.0f) < 1.0e-3f);
    CHECK(std::abs(mRest.com_local_m[0]) < 0.01f); // symmetric left/right
    CHECK(std::abs(mRest.com_local_m[2]) < 0.05f); // symmetric front/rear
    CHECK(mRest.inertia_local_kg_m2[0] > 1000.0f); // Ixx (pitch)
    CHECK(mRest.inertia_local_kg_m2[4] > 1000.0f); // Iyy (yaw)
    CHECK(mRest.inertia_local_kg_m2[8] > 500.0f);  // Izz (roll)

    auto shiftedMats = restMats;
    shiftedMats[0].upper[14] -= 0.45f; // shift FL leg forward (-Z)
    shiftedMats[0].lower[14] -= 0.70f;
    shiftedMats[0].foot[14] -= 0.90f;
    const auto mShifted = offroad::physics::QuadWalkerController::computeCompositeMassProperties(kIdentity, shiftedMats);
    CHECK(mShifted.com_local_m[2] < mRest.com_local_m[2] - 0.02f); // CoM moved forward (-Z)
    CHECK(mShifted.inertia_local_kg_m2[0] > mRest.inertia_local_kg_m2[0]); // pitch inertia increased

    auto flatRay = [](const std::array<float, 3>& o, const std::array<float, 3>& d) {
        offroad::physics::QuadWalkerRaycastHit h{};
        if (o[1] >= 0.0f && o[1] + d[1] <= 0.0f) {
            h.hit = true;
            h.distance_m = o[1];
            h.position = {o[0], 0.0f, o[2]};
            h.normal = {0.0f, 1.0f, 0.0f};
        }
        return h;
    };

    // 2. Idle equilibrium on flat ground balances F_grav = 2400 * 9.81 = 23544 N with zero velocity.
    offroad::physics::QuadWalkerStepInput in{};
    in.chassis_world_matrix = kIdentity;
    in.dt = 1.0f / 60.0f;
    for (int i = 0; i < 120; ++i) {
        (void)controller.step(in, flatRay);
    }
    const auto& idleBm = controller.bodyMotion();
    const float sumFn =
        idleBm.foot_normal_forces_n[0] + idleBm.foot_normal_forces_n[1] +
        idleBm.foot_normal_forces_n[2] + idleBm.foot_normal_forces_n[3];
    CHECK(std::abs(sumFn - 2400.0f * 9.81f) < 250.0f);
    CHECK(std::abs(idleBm.lin_vel_mps[1]) < 0.01f);
    CHECK(std::abs(idleBm.ang_vel_rad_s[0]) < 0.01f);
    CHECK(std::abs(idleBm.ang_vel_rad_s[2]) < 0.01f);

    // 3. Walking (2-foot diagonal support + real accel/decel) yields bounded physics heave/pitch/roll.
    float minHeave = 1.0f;
    float maxHeave = -1.0f;
    float maxAbsRoll = 0.0f;
    float maxAbsPitch = 0.0f;
    float maxDrift = 0.0f;
    in.drive_input = 0.7f;
    for (int i = 0; i < 180; ++i) {
        in.linear_velocity_world[2] = -2.0f - 0.8f * std::sin(static_cast<float>(i) * 0.08f);
        in.linear_velocity_world[0] = 0.5f * std::sin(static_cast<float>(i) * 0.05f);
        (void)controller.step(in, flatRay);
        const auto& bm = controller.bodyMotion();
        minHeave = std::min(minHeave, bm.heave_m);
        maxHeave = std::max(maxHeave, bm.heave_m);
        maxAbsRoll = std::max(maxAbsRoll, std::abs(bm.roll_rad));
        maxAbsPitch = std::max(maxAbsPitch, std::abs(bm.pitch_rad));
        for (std::size_t li = 0; li < 4; ++li) {
            if (controller.legs()[li].grounded && !controller.legs()[li].swinging) {
                maxDrift = std::max(maxDrift, controller.legs()[li].anchor_drift_m);
            }
        }
    }
    const float peakToPeakHeave = maxHeave - minHeave;
    CHECK(peakToPeakHeave >= 0.012f && peakToPeakHeave <= 0.12f);
    CHECK(maxAbsPitch >= 0.004f && maxAbsPitch <= 0.090f);
    CHECK(maxAbsRoll >= 0.003f && maxAbsRoll <= 0.080f);
    CHECK(maxDrift < 0.02f);

    // 4. Returning to idle settles cleanly back to zero velocity and near-zero offset.
    in.linear_velocity_world = {0.0f, 0.0f, 0.0f};
    in.drive_input = 0.0f;
    in.steer_input = 0.0f;
    for (int i = 0; i < 180; ++i) {
        (void)controller.step(in, flatRay);
    }
    const auto& settledBm = controller.bodyMotion();
    CHECK(std::abs(settledBm.heave_m) < 0.008f);
    CHECK(std::abs(settledBm.pitch_rad) < 0.008f);
    CHECK(std::abs(settledBm.roll_rad) < 0.008f);
    CHECK(std::abs(settledBm.lin_vel_mps[1]) < 0.02f);

    // 5. Tilted slope response (12 deg pitch down forward): real gravity shifts pos_offset_m[2] & pitch.
    const float slopeRad = 12.0f * (3.14159265f / 180.0f);
    const float cs = std::cos(slopeRad);
    const float sn = std::sin(slopeRad);
    const std::array<float, 16> slopeMat{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, cs,   -sn,  0.0f,
        0.0f, sn,   cs,   0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    offroad::physics::QuadWalkerController slopeCtrl;
    slopeCtrl.reset(slopeMat);
    auto slopeRay = [&](const std::array<float, 3>& o, const std::array<float, 3>& d) {
        offroad::physics::QuadWalkerRaycastHit h{};
        const float gy = o[2] * std::tan(slopeRad);
        if (o[1] >= gy && o[1] + d[1] <= gy) {
            h.hit = true;
            h.distance_m = o[1] - gy;
            h.position = {o[0], gy, o[2]};
            h.normal = {0.0f, cs, -sn};
        }
        return h;
    };
    offroad::physics::QuadWalkerStepInput slopeIn{};
    slopeIn.chassis_world_matrix = slopeMat;
    slopeIn.dt = 1.0f / 60.0f;
    for (int i = 0; i < 90; ++i) {
        (void)slopeCtrl.step(slopeIn, slopeRay);
    }
    const auto& slopeBm = slopeCtrl.bodyMotion();
    CHECK(std::abs(slopeBm.pos_offset_m[2]) > 0.01f); // real gravity pulls torso downhill along slope
    CHECK(std::abs(slopeBm.pitch_rad) > 0.002f);       // real gravitational torque tilts torso
}

void testCrouchLocksAndLowRange() {
    auto flatRay = [](const std::array<float, 3>& o, const std::array<float, 3>& d) {
        offroad::physics::QuadWalkerRaycastHit h{};
        if (o[1] >= 0.0f && o[1] + d[1] <= 0.0f) {
            h.hit = true;
            h.distance_m = o[1];
            h.position = {o[0], 0.0f, o[2]};
            h.normal = {0.0f, 1.0f, 0.0f};
        }
        return h;
    };

    // 1. Crouch smoothly lowers torso with all 4 feet grounded & valid IK, no belly clipping.
    offroad::physics::QuadWalkerController ctrl;
    ctrl.reset(kIdentity);
    ctrl.toggleCrouch();
    CHECK(ctrl.isCrouchRequested());
    offroad::physics::QuadWalkerStepInput in{};
    in.chassis_world_matrix = kIdentity;
    in.dt = 1.0f / 60.0f;
    for (int i = 0; i < 65; ++i) {
        (void)ctrl.step(in, flatRay);
    }
    CHECK(ctrl.crouchAmount() > 0.99f);
    CHECK(ctrl.crouchDropMeters() >= 0.80f && ctrl.crouchDropMeters() <= 0.90f);
    const float bellyY = ctrl.geometry().belly_clearance_m - ctrl.crouchDropMeters();
    CHECK(bellyY >= 0.22f); // safe ground clearance
    for (std::size_t li = 0; li < 4; ++li) {
        CHECK(ctrl.legs()[li].grounded);
        CHECK(!ctrl.legs()[li].ik.clamped);
        CHECK(ctrl.legs()[li].anchor_drift_m < 0.02f);
    }

    // Pressing crouch toggle again smoothly stands back up.
    ctrl.toggleCrouch();
    CHECK(!ctrl.isCrouchRequested());
    for (int i = 0; i < 65; ++i) {
        (void)ctrl.step(in, flatRay);
    }
    CHECK(ctrl.crouchAmount() < 0.01f);
    CHECK(ctrl.crouchDropMeters() < 0.01f);

    // Throttle or steering while crouched auto-triggers stand-up.
    ctrl.setCrouchRequested(true);
    for (int i = 0; i < 60; ++i) {
        (void)ctrl.step(in, flatRay);
    }
    CHECK(ctrl.isCrouchRequested());
    in.drive_input = 0.5f;
    (void)ctrl.step(in, flatRay);
    CHECK(!ctrl.isCrouchRequested());

    in.drive_input = 0.0f;
    ctrl.setCrouchRequested(true);
    for (int i = 0; i < 60; ++i) {
        (void)ctrl.step(in, flatRay);
    }
    CHECK(ctrl.isCrouchRequested());
    in.steer_input = 0.6f;
    (void)ctrl.step(in, flatRay);
    CHECK(!ctrl.isCrouchRequested());

    // 2. PhysicsWorld: locked 4WD & diff-lock + Low Range (L) ~0.5x cruise speed.
    auto runCruise = [](bool lowRange, bool& out4wd, bool& outDiff) {
        std::string err;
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

        offroad::physics::PhysicsConfig pc{};
        auto world = offroad::physics::PhysicsWorld::create(pc, err);
        CHECK(world.has_value());
        if (!world) return 0.0f;
        CHECK(world->createTerrainCollider(terrain, err));
        const auto spec = offroad::vehicle::quadWalkerSpec();
        offroad::physics::VehicleSuspensionConfig vc{};
        vc.is_walker = true;
        vc.chassis.mass_kg = spec.mass_kg;
        vc.chassis.half_extents = spec.chassis_half_extents;
        vc.chassis.center_offset_y = spec.chassis_center_offset_y;
        vc.chassis.com_offset_y = spec.com_offset_y;
        vc.chassis.initial_position = {0.0f, 0.05f, 0.0f};
        CHECK(world->createSuspendedVehicle(vc, err));

        // Attempt to turn off 4WD and diff-lock — must remain locked ON.
        world->setFourWheelDrive(false);
        world->toggleFourWheelDrive();
        world->setDiffLocks(false);
        world->toggleDiffLocks();
        out4wd = world->isFourWheelDrive() && world->vehicleTelemetry().four_wheel_drive_enabled;
        outDiff = world->isDiffLocksEnabled() && world->vehicleTelemetry().diff_locks_enabled;

        world->setLowRange(lowRange);
        world->setPaused(false);
        world->setDriveTarget(1.0f);
        for (int s = 0; s < 180; ++s) { // 3.0 s
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        return world->vehicleTelemetry().chassis_speed_mps;
    };

    bool hi4wd = false, hiDiff = false, lo4wd = false, loDiff = false;
    const float hiSpeed = runCruise(false, hi4wd, hiDiff);
    const float loSpeed = runCruise(true, lo4wd, loDiff);
    CHECK(hi4wd && hiDiff && lo4wd && loDiff);
    CHECK(hiSpeed > 2.5f);
    CHECK(loSpeed > 1.0f && loSpeed < hiSpeed * 0.65f && loSpeed > hiSpeed * 0.35f);

    // 3. Crouching (X) in shallow/mid lagoon water submerges & washes lower chassis (whereas standing keeps belly dry).
    {
        std::string err;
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
        offroad::physics::PhysicsConfig pc{};
        auto world = offroad::physics::PhysicsWorld::create(pc, err);
        CHECK(world.has_value());
        CHECK(world->createTerrainCollider(terrain, err));
        const auto spec = offroad::vehicle::quadWalkerSpec();
        offroad::physics::VehicleSuspensionConfig vc{};
        vc.is_walker = true;
        vc.chassis.mass_kg = spec.mass_kg;
        vc.chassis.half_extents = spec.chassis_half_extents;
        vc.chassis.center_offset_y = spec.chassis_center_offset_y;
        vc.chassis.com_offset_y = spec.com_offset_y;
        vc.chassis.initial_position = {0.0f, 0.05f, 0.0f};
        CHECK(world->createSuspendedVehicle(vc, err));

        // First drive on dry land to build up dirt on lower chassis.
        world->setPaused(false);
        world->setDriveTarget(1.0f);
        for (int s = 0; s < 360; ++s) { // 6.0 s dry walking
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        world->setDriveTarget(0.0f);
        for (int s = 0; s < 60; ++s) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const float chDirtDry = world->walkerDiagnostics().dirt_state.chassis_lower.dirt;
        CHECK(chDirtDry > 0.02f);

        // Place lagoon water at 0.90 m deep (below upright belly 1.20 m, well above crouched belly ~0.32 m).
        const auto pos = world->chassisPosition();
        offroad::physics::WaterPhysicsConfig wc{};
        wc.enabled = true;
        wc.water_level_y = 0.90f;
        wc.world_min_x = pos[0] - 20.0f;
        wc.world_min_z = pos[2] - 20.0f;
        wc.world_size_x = 40.0f;
        wc.world_size_z = 40.0f;
        world->setWaterPhysicsConfig(wc);

        // Standing upright at the exact same spot: belly stays dry and dirty.
        for (int s = 0; s < 90; ++s) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto afterUpright = world->walkerDiagnostics().dirt_state;
        CHECK(afterUpright.chassis_lower.dirt >= chDirtDry * 0.98f);
        CHECK(afterUpright.chassis_lower.wetness < 0.05f);

        // Now crouch (X): lower chassis drops under 0.90 m water, washes permanently, and gets wet.
        world->setWalkerCrouch(true);
        for (int s = 0; s < 150; ++s) { // 2.5 s (crouch + soak)
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto afterCrouchWater = world->walkerDiagnostics().dirt_state;
        CHECK(afterCrouchWater.chassis_lower.dirt < chDirtDry * 0.25f);
        CHECK(afterCrouchWater.chassis_lower.wetness > 0.70f);
        CHECK(afterCrouchWater.chassis_washed_local_y_m > 1.50f);
    }
}

void testLagoonIceSupportAndBreaking() {
    auto makeLagoonWorld = [](float iceThicknessM, offroad::world::LagoonIceSystem& iceSys) {
        std::string err;
        offroad::world::TerrainData terrain{};
        terrain.config.sample_count_x = 65;
        terrain.config.sample_count_z = 65;
        terrain.config.cell_size = 2.0f;
        terrain.config.origin_x = -64.0f;
        terrain.config.origin_z = -64.0f;
        terrain.heights.assign(
            static_cast<std::size_t>(terrain.config.sample_count_x) *
                static_cast<std::size_t>(terrain.config.sample_count_z),
            -1.25f // deep lagoon bed below water_level_y = -0.25
        );

        offroad::physics::WaterPhysicsConfig wc{};
        wc.enabled = true;
        wc.water_level_y = -0.25f;
        wc.world_min_x = -40.0f;
        wc.world_min_z = -40.0f;
        wc.world_size_x = 80.0f;
        wc.world_size_z = 80.0f;

        offroad::world::LagoonIceConfig iceCfg{};
        iceCfg.resolution = 64;
        iceCfg.world_min_x = wc.world_min_x;
        iceCfg.world_min_z = wc.world_min_z;
        iceCfg.world_size_x = wc.world_size_x;
        iceCfg.world_size_z = wc.world_size_z;
        iceCfg.water_level_y = wc.water_level_y;
        iceSys.configure(iceCfg, &terrain);
        iceSys.setUniformThickness(iceThicknessM);

        offroad::physics::PhysicsConfig pc{};
        auto world = offroad::physics::PhysicsWorld::create(pc, err);
        CHECK(world.has_value());
        CHECK(world->createTerrainCollider(terrain, err));
        world->setWaterPhysicsConfig(wc);
        world->setLagoonIceSystem(&iceSys);

        const auto spec = offroad::vehicle::quadWalkerSpec();
        offroad::physics::VehicleSuspensionConfig vc{};
        vc.is_walker = true;
        vc.chassis.mass_kg = spec.mass_kg;
        vc.chassis.half_extents = spec.chassis_half_extents;
        vc.chassis.center_offset_y = spec.chassis_center_offset_y;
        vc.chassis.com_offset_y = spec.com_offset_y;
        vc.chassis.initial_position = {0.0f, -0.20f, 0.0f};
        CHECK(world->createSuspendedVehicle(vc, err));
        world->setPaused(false);
        return world;
    };

    // 1. Thin ice (~8 cm, cap ~512 kg) breaks cleanly under walker feet and feet plunge into water.
    {
        offroad::world::LagoonIceSystem thinIce;
        auto world = makeLagoonWorld(0.08f, thinIce);
        for (int i = 0; i < 60; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto wd = world->walkerDiagnostics();
        bool anyBroken = false;
        bool anySubmerged = false;
        for (std::size_t li = 0; li < 4; ++li) {
            const auto& sole = world->interpolatedWalkerLegWorldMatrices()[li].foot;
            const auto s = thinIce.sampleAt(sole[12], sole[14]);
            if (s.in_domain && s.intact_mask < 0.5f) {
                anyBroken = true;
            }
            if (wd.legs[li].water_submersion_m > 0.10f) {
                anySubmerged = true;
            }
        }
        CHECK(anyBroken);
        CHECK(anySubmerged);
    }

    // 2. Thick ice (~20 cm, cap ~3200 kg > 2400 kg) supports walker cleanly at ice top surface.
    {
        offroad::world::LagoonIceSystem thickIce;
        auto world = makeLagoonWorld(0.20f, thickIce);
        for (int i = 0; i < 60; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto wd = world->walkerDiagnostics();
        for (std::size_t li = 0; li < 4; ++li) {
            const auto& footMat = world->interpolatedWalkerLegWorldMatrices()[li].foot;
            const auto s = thickIce.sampleAt(footMat[12], footMat[14]);
            CHECK(s.in_domain && s.intact_mask > 0.5f);
            CHECK(wd.legs[li].water_submersion_m < 0.01f);
            CHECK(world->isWheelOnIce(li));
        }
        CHECK(world->chassisPosition()[1] > -0.45f); // supported above -1.25 m lagoon floor
    }

    // 3. Crouching (X) over thin ice (~9.5 cm, cap ~722 kg) breaks the ice directly under the chassis center.
    {
        offroad::world::LagoonIceSystem thinIce;
        auto world = makeLagoonWorld(0.095f, thinIce);
        for (int i = 0; i < 60; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        world->setWalkerCrouch(true);
        for (int i = 0; i < 90; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto cp = world->chassisPosition();
        const auto centerSample = thinIce.sampleAt(cp[0], cp[2]);
        CHECK(centerSample.in_domain && centerSample.intact_mask < 0.5f);
    }

    // 4. Crouching (X) over thick ice (~20 cm, cap ~3200 kg > 2400 kg) keeps center ice intact.
    {
        offroad::world::LagoonIceSystem thickIce;
        auto world = makeLagoonWorld(0.20f, thickIce);
        for (int i = 0; i < 60; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        world->setWalkerCrouch(true);
        for (int i = 0; i < 90; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto cp = world->chassisPosition();
        const auto centerSample = thickIce.sampleAt(cp[0], cp[2]);
        CHECK(centerSample.in_domain && centerSample.intact_mask > 0.5f);
    }

    // 5. Stationary submerged legs allow ice to refreeze & lock in place; moving breaks free.
    {
        offroad::world::LagoonIceSystem freezeIce;
        auto world = makeLagoonWorld(0.06f, freezeIce);
        // Step 1: initial plunge breaks the thin 6 cm ice under the 4 feet.
        for (int i = 0; i < 45; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        // Step 2: stand completely still in -10 C freezing weather so water refreezes around the legs
        // (matching the ~5 -> 13 cm moderate freeze-in observed in playtesting).
        for (int i = 0; i < 360; ++i) { // 6.0 s of freezing while stationary
            freezeIce.update(-10.0f, 1.0f / 60.0f);
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto wdFrozen = world->walkerDiagnostics();
        bool anyRefrozen = false;
        bool anyLegFrozenFlag = false;
        for (std::size_t li = 0; li < 4; ++li) {
            const auto& footMat = world->interpolatedWalkerLegWorldMatrices()[li].foot;
            const auto s = freezeIce.sampleAt(footMat[12], footMat[14]);
            if (s.in_domain && s.intact_mask > 0.25f && s.thickness_m > 0.04f) {
                anyRefrozen = true;
            }
            if (wdFrozen.legs[li].frozen_in_ice) {
                anyLegFrozenFlag = true;
            }
        }
        CHECK(anyRefrozen);
        CHECK(anyLegFrozenFlag);
        CHECK(wdFrozen.ice_entrapment >= 0.40f);

        // Step 3: apply throttle to break free — ice shatters and entrapment clears.
        world->setDriveTarget(1.0f);
        bool sawBreakEvent = false;
        for (int i = 0; i < 150; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
            std::array<float, 2> brkXZ{};
            if (world->consumeIceBreakImpulseXZ(brkXZ)) {
                sawBreakEvent = true;
            }
        }
        CHECK(sawBreakEvent);
        CHECK(world->walkerDiagnostics().ice_entrapment < 0.20f);
    }
}

void testPerLegFreezeBreakoutAndBellyLock() {
    auto flatRay = [](const std::array<float, 3>& o, const std::array<float, 3>& d) {
        offroad::physics::QuadWalkerRaycastHit h{};
        if (o[1] >= 0.0f && o[1] + d[1] <= 0.0f) {
            h.hit = true;
            h.distance_m = o[1];
            h.position = {o[0], 0.0f, o[2]};
            h.normal = {0.0f, 1.0f, 0.0f};
        }
        return h;
    };

    // 1. Single-leg freeze (FR only frozen, FL/RL/RR dry):
    //    - FR stays hard-pinned to its immutable anchor (zero sliding/sub jumps).
    //    - The 3 unfrozen legs stay alive (freq > 0, phase advancing, swinging).
    //    - Pull force on FR and VMC torso strain are non-zero.
    //    - Zero leaking creep drive force pushes chassis backward past tether.
    {
        offroad::physics::QuadWalkerController ctrl;
        ctrl.reset(kIdentity);
        const std::array<float, 3> frAnchor{1.05f, -0.35f, -1.35f};

        offroad::physics::QuadWalkerStepInput in{};
        in.chassis_world_matrix = kIdentity;
        in.drive_input = -1.0f; // holding full reverse
        in.leg_frozen = {false, true, false, false};
        in.leg_ice_freeze = {0.0f, 1.0f, 0.0f, 0.0f};
        in.leg_has_anchor = {false, true, false, false};
        in.leg_frozen_anchors[1] = frAnchor;
        in.ice_hold_factor = 1.0f;
        in.dt = 1.0f / 60.0f;

        const float startPhase = ctrl.legs()[0].phase;
        bool sawFreeLegSwing = false;
        float maxPullN = 0.0f;
        float maxStrainPitch = 0.0f;
        float maxFrAnchorDrift = 0.0f;
        float maxFrYDelta = 0.0f;
        for (int s = 0; s < 90; ++s) {
            const auto out = ctrl.step(in, flatRay);
            const auto& legs = ctrl.legs();
            const auto& d = ctrl.diagnostics();
            CHECK(d.gait_freq_hz > 0.5f);
            CHECK(!legs[1].swinging);
            CHECK(legs[1].frozen_in_ice);
            maxFrAnchorDrift = std::max(maxFrAnchorDrift, legs[1].anchor_drift_m);
            maxFrYDelta = std::max(maxFrYDelta, std::abs(legs[1].foot_world_sole[1] - frAnchor[1]));
            maxPullN = std::max(maxPullN, out.frozen_leg_pull_forces_n[1]);
            maxStrainPitch = std::max(maxStrainPitch, std::abs(ctrl.bodyMotion().pitch_rad));
            if (legs[0].swinging || legs[2].swinging || legs[3].swinging) {
                sawFreeLegSwing = true;
            }
            // Anchor tether pulls strictly toward equilibrium (never leaking backward push along +Z).
            CHECK(out.drive_force_world[2] <= 50.0f);
        }
        const float endPhase = ctrl.legs()[0].phase;
        CHECK(sawFreeLegSwing);
        CHECK(std::abs(endPhase - startPhase) > 0.05f);
        CHECK(maxPullN > 5000.0f);
        CHECK(maxStrainPitch > 0.002f);
        CHECK(maxFrYDelta < 1.0e-4f);
        CHECK(maxFrAnchorDrift < 0.12f);
    }

    // 2. Single-leg freeze in PhysicsWorld on THICK ice (~20 cm):
    //    Holding reverse keeps FR locked with zero net backward creep & zero sub= jumps.
    {
        std::string err;
        offroad::world::TerrainData terrain{};
        terrain.config.sample_count_x = 65;
        terrain.config.sample_count_z = 65;
        terrain.config.cell_size = 2.0f;
        terrain.config.origin_x = -64.0f;
        terrain.config.origin_z = -64.0f;
        terrain.heights.assign(
            static_cast<std::size_t>(terrain.config.sample_count_x) *
                static_cast<std::size_t>(terrain.config.sample_count_z),
            -0.65f
        );
        // Only FR side has deep lagoon water (-0.80 m); FL/RL/RR stand on dry sand at Y=0.
        for (int z = 0; z < terrain.config.sample_count_z; ++z) {
            const float wz = terrain.config.origin_z + static_cast<float>(z) * terrain.config.cell_size;
            for (int x = 0; x < terrain.config.sample_count_x; ++x) {
                const float wx = terrain.config.origin_x + static_cast<float>(x) * terrain.config.cell_size;
                const bool frPit = (wx > 0.1f && wx < 3.8f && wz < 0.2f && wz > -4.5f);
                terrain.heights[static_cast<std::size_t>(z) * terrain.config.sample_count_x + x] =
                    frPit ? -0.80f : 0.0f;
            }
        }

        offroad::physics::WaterPhysicsConfig wc{};
        wc.enabled = true;
        wc.water_level_y = -0.15f;
        wc.world_min_x = 0.0f;
        wc.world_min_z = -4.0f;
        wc.world_size_x = 4.0f;
        wc.world_size_z = 4.0f;

        offroad::world::LagoonIceConfig iceCfg{};
        iceCfg.resolution = 32;
        iceCfg.world_min_x = wc.world_min_x;
        iceCfg.world_min_z = wc.world_min_z;
        iceCfg.world_size_x = wc.world_size_x;
        iceCfg.world_size_z = wc.world_size_z;
        iceCfg.water_level_y = wc.water_level_y;

        offroad::world::LagoonIceSystem thickIce;
        thickIce.configure(iceCfg, &terrain);
        thickIce.setUniformThickness(0.20f); // ~72 kN breakout limit -> holds firmly!
        // Punch hole directly under FR so its foot plunges into water and then refreezes.
        thickIce.fractureDisc(1.05f, -1.35f, 0.70f, 0.0f, -1.0f, 0.0f, 1.0e9f);

        offroad::physics::PhysicsConfig pc{};
        auto world = offroad::physics::PhysicsWorld::create(pc, err);
        CHECK(world.has_value());
        CHECK(world->createTerrainCollider(terrain, err));
        world->setWaterPhysicsConfig(wc);
        world->setLagoonIceSystem(&thickIce);

        const auto spec = offroad::vehicle::quadWalkerSpec();
        offroad::physics::VehicleSuspensionConfig vc{};
        vc.is_walker = true;
        vc.chassis.mass_kg = spec.mass_kg;
        vc.chassis.half_extents = spec.chassis_half_extents;
        vc.chassis.center_offset_y = spec.chassis_center_offset_y;
        vc.chassis.com_offset_y = spec.com_offset_y;
        vc.chassis.initial_position = {0.0f, 0.05f, 0.0f};
        CHECK(world->createSuspendedVehicle(vc, err));
        world->setPaused(false);

        // Settle FR submerged in the pit, then refreeze to thick ~20 cm ice.
        for (int i = 0; i < 45; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        thickIce.setUniformThickness(0.20f);
        for (int i = 0; i < 120; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto frFrozen = world->walkerDiagnostics();
        CHECK(frFrozen.legs[1].frozen_in_ice);
        CHECK(!frFrozen.legs[0].frozen_in_ice);
        CHECK(!frFrozen.legs[2].frozen_in_ice);
        CHECK(!frFrozen.legs[3].frozen_in_ice);

        const float anchorSubM = frFrozen.legs[1].water_submersion_m;
        const float startZ = world->chassisPosition()[2];
        float maxBackDriftM = 0.0f;
        float maxSubJumpM = 0.0f;
        bool sawActiveGait = false;
        world->setDriveTarget(-1.0f); // full reverse against thick ~20 cm ice
        for (int i = 0; i < 180; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
            const auto d = world->walkerDiagnostics();
            maxBackDriftM = std::max(maxBackDriftM, std::abs(world->chassisPosition()[2] - startZ));
            maxSubJumpM = std::max(maxSubJumpM, std::abs(d.legs[1].water_submersion_m - anchorSubM));
            if (d.gait_freq_hz > 0.5f && (d.legs[0].swinging || d.legs[2].swinging || d.legs[3].swinging)) {
                sawActiveGait = true;
            }
        }
        const auto afterPull = world->walkerDiagnostics();
        CHECK(afterPull.legs[1].frozen_in_ice); // thick 20 cm ice holds firmly!
        CHECK(maxBackDriftM < 0.14f);           // zero backward creep!
        CHECK(maxSubJumpM < 0.01f);             // zero sub= plateau jumps!
        CHECK(sawActiveGait);                   // 3 unfrozen legs actively struggle!
        CHECK(world->vehicleTelemetry().force_budget.tire_drive_force_n < 1.0f);

        // 2b. Thinner refrozen ice (~9 cm, ~14.6 kN breakout limit):
        //     Pulling with the 3 free legs cracks FR free, calls fractureDisc, and resumes walking!
        thickIce.setUniformThickness(0.09f);
        bool sawThinBreak = false;
        world->setDriveTarget(-1.0f);
        for (int i = 0; i < 180; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
            std::array<float, 2> brkXZ{};
            if (world->consumeIceBreakImpulseXZ(brkXZ)) {
                sawThinBreak = true;
            }
        }
        const auto afterBreak = world->walkerDiagnostics();
        CHECK(sawThinBreak);
        CHECK(!afterBreak.legs[1].frozen_in_ice);
        CHECK(world->chassisPosition()[2] > startZ + 0.50f); // actually walked backward after breaking free!
    }

    // 3. Belly freeze (X) on thick ice stays rigidly locked until breakout.
    {
        offroad::physics::QuadWalkerController ctrl;
        ctrl.reset(kIdentity);
        ctrl.setCrouchRequested(true);
        offroad::physics::QuadWalkerStepInput in{};
        in.chassis_world_matrix = kIdentity;
        in.dt = 1.0f / 60.0f;
        for (int i = 0; i < 70; ++i) {
            (void)ctrl.step(in, flatRay);
        }
        const std::array<float, 3> bellyAnchor{0.0f, 0.0f, 0.0f};
        in.belly_frozen_hold = true;
        in.belly_has_anchor = true;
        in.belly_frozen_anchor = bellyAnchor;
        in.drive_input = 1.0f;
        const auto out = ctrl.step(in, flatRay);
        CHECK(out.belly_break_pull_force_n > 10000.0f);
        CHECK(ctrl.diagnostics().gait_freq_hz == 0.0f);
        CHECK(std::abs(out.drive_force_world[2]) < 1.0f); // zero leaking forward creep force!
    }

    // 4. Two-frozen / two-free stability (FL & FR frozen in thick ~24 cm ice, RL & RR free):
    //    - Idle: suspension forces and chassis settle cleanly (zero 4.2 <-> 7.2 kN oscillation).
    //    - Reverse pull: BOTH FL and FR report balanced pull > 0, zero HIT<->AIR flicker,
    //      smooth bounded frame-to-frame force deltas, and zero backward creep.
    {
        std::string err;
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
        // Front half (z < 0) is deep lagoon bed (-1.05 m); rear half (z >= 0) is shallower (-0.55 m).
        for (int z = 0; z < terrain.config.sample_count_z; ++z) {
            const float wz = terrain.config.origin_z + static_cast<float>(z) * terrain.config.cell_size;
            for (int x = 0; x < terrain.config.sample_count_x; ++x) {
                const float wx = terrain.config.origin_x + static_cast<float>(x) * terrain.config.cell_size;
                const bool inFrontPit = (wx > -2.5f && wx < 2.5f && wz < -0.3f && wz > -3.5f);
                terrain.heights[static_cast<std::size_t>(z) * terrain.config.sample_count_x + x] =
                    inFrontPit ? -1.05f : 0.0f;
            }
        }

        offroad::physics::WaterPhysicsConfig wc{};
        wc.enabled = true;
        wc.water_level_y = -0.10f;
        wc.world_min_x = -4.0f;
        wc.world_min_z = -4.0f;
        wc.world_size_x = 8.0f;
        wc.world_size_z = 4.2f;

        offroad::world::LagoonIceConfig iceCfg{};
        iceCfg.resolution = 32;
        iceCfg.world_min_x = wc.world_min_x;
        iceCfg.world_min_z = wc.world_min_z;
        iceCfg.world_size_x = wc.world_size_x;
        iceCfg.world_size_z = wc.world_size_z;
        iceCfg.water_level_y = wc.water_level_y;

        offroad::world::LagoonIceSystem ice24;
        ice24.configure(iceCfg, &terrain);
        ice24.setUniformThickness(0.24f);
        // Break holes directly under FL & FR so front pair plunges and refreezes.
        ice24.fractureDisc(-0.85f, -1.35f, 0.70f, 0.0f, -1.0f, 0.0f, 1.0e9f);
        ice24.fractureDisc(+0.85f, -1.35f, 0.70f, 0.0f, -1.0f, 0.0f, 1.0e9f);

        offroad::physics::PhysicsConfig pc{};
        auto world = offroad::physics::PhysicsWorld::create(pc, err);
        CHECK(world.has_value());
        CHECK(world->createTerrainCollider(terrain, err));
        world->setWaterPhysicsConfig(wc);
        world->setLagoonIceSystem(&ice24);

        const auto spec = offroad::vehicle::quadWalkerSpec();
        offroad::physics::VehicleSuspensionConfig vc{};
        vc.is_walker = true;
        vc.chassis.mass_kg = spec.mass_kg;
        vc.chassis.half_extents = spec.chassis_half_extents;
        vc.chassis.center_offset_y = spec.chassis_center_offset_y;
        vc.chassis.com_offset_y = spec.com_offset_y;
        vc.chassis.initial_position = {0.0f, 0.05f, 0.0f};
        CHECK(world->createSuspendedVehicle(vc, err));
        world->setPaused(false);

        // Settle FL & FR into the front pit, then refreeze to thick ~24 cm ice.
        for (int i = 0; i < 60; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        ice24.setUniformThickness(0.24f);
        for (int i = 0; i < 120; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto dIdleInit = world->walkerDiagnostics();
        CHECK(dIdleInit.legs[0].frozen_in_ice);
        CHECK(dIdleInit.legs[1].frozen_in_ice);
        CHECK(!dIdleInit.legs[2].frozen_in_ice);
        CHECK(!dIdleInit.legs[3].frozen_in_ice);

        // Idle stability check: 60 frames with thr=0, steer=0.
        std::array<float, 4> prevF{};
        float maxIdleForceDeltaN = 0.0f;
        for (int i = 0; i < 60; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
            const auto vt = world->vehicleTelemetry();
            for (std::size_t li = 0; li < 4; ++li) {
                if (i > 0) {
                    maxIdleForceDeltaN = std::max(maxIdleForceDeltaN, std::abs(vt.wheels[li].spring_force_n - prevF[li]));
                }
                prevF[li] = vt.wheels[li].spring_force_n;
            }
        }
        CHECK(maxIdleForceDeltaN < 250.0f);

        // Reverse pull stability check: 180 frames at full reverse against thick ~24 cm ice.
        const float startZ = world->chassisPosition()[2];
        float maxPullForceDeltaN = 0.0f;
        float maxDriftZ = 0.0f;
        bool sawBalancedPull = false;
        bool sawAirFlicker = false;
        bool sawRearActive = false;
        world->setDriveTarget(-1.0f);
        for (int i = 0; i < 180; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
            const auto vt = world->vehicleTelemetry();
            const auto wd = world->walkerDiagnostics();
            maxDriftZ = std::max(maxDriftZ, std::abs(world->chassisPosition()[2] - startZ));
            if (wd.legs[2].swinging || wd.legs[3].swinging) {
                sawRearActive = true;
            }
            if (i >= 30) {
                if (wd.legs[0].ice_pull_force_n > 1000.0f &&
                    wd.legs[1].ice_pull_force_n > 1000.0f &&
                    std::abs(wd.legs[0].ice_pull_force_n - wd.legs[1].ice_pull_force_n) < 1.0f) {
                    sawBalancedPull = true;
                }
                for (std::size_t li = 0; li < 4; ++li) {
                    if (!wd.legs[li].swinging && !vt.wheels[li].has_contact) {
                        sawAirFlicker = true;
                    }
                    maxPullForceDeltaN = std::max(maxPullForceDeltaN, std::abs(vt.wheels[li].spring_force_n - prevF[li]));
                }
            }
            for (std::size_t li = 0; li < 4; ++li) {
                prevF[li] = vt.wheels[li].spring_force_n;
            }
        }
        std::cout << "[QuadWalker 2Frz] idleDF=" << maxIdleForceDeltaN
                  << "N pullDF=" << maxPullForceDeltaN
                  << "N driftZ=" << maxDriftZ << "m\n";
        CHECK(sawBalancedPull);
        CHECK(!sawAirFlicker);
        CHECK(sawRearActive);
        CHECK(maxDriftZ < 0.08f);
        CHECK(maxPullForceDeltaN < 1200.0f);
        CHECK(world->walkerDiagnostics().legs[0].frozen_in_ice);
        CHECK(world->walkerDiagnostics().legs[1].frozen_in_ice);
    }
}

void testTiltedWaterlineChassisWetting() {
    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    constexpr std::uint32_t kGX = offroad::physics::QuadWalkerDirtState::kHullGridX;
    constexpr std::uint32_t kGZ = offroad::physics::QuadWalkerDirtState::kHullGridZ;

    // 1. Level mid-depth crouch (water at local Y = 1.62 m: belly & hazard strip submerged,
    //    upper olive armor & roof [1.72..2.58 m] clearly above water).
    {
        offroad::physics::QuadWalkerController ctrl;
        ctrl.reset(kIdentity);

        // Soil upper hull & lower hull first on dry land.
        offroad::physics::QuadWalkerDirtInput dryWalk{};
        dryWalk.dt = 1.0f / 60.0f;
        dryWalk.horiz_speed_mps = 3.2f;
        for (int i = 0; i < 480; ++i) {
            dryWalk.touchdown_event.fill((i % 30) == 0);
            ctrl.updateDirt(dryWalk);
        }
        const float upperDirtBefore = ctrl.dirtState().chassis_upper.dirt;
        const float lowerDirtBefore = ctrl.dirtState().chassis_lower.dirt;
        CHECK(upperDirtBefore > 0.005f);
        CHECK(lowerDirtBefore > 0.02f);

        // Dunk level hull to Y = 1.62 m (bellySub = 0.42 m, upperSub = 0.07 m < 0.21 m upper olive wall).
        offroad::physics::QuadWalkerDirtInput dunkIn{};
        dunkIn.dt = 1.0f / 60.0f;
        dunkIn.air_temperature_c = 10.0f;
        dunkIn.chassis_belly_submersion_m = 0.42f;
        dunkIn.chassis_upper_submersion_m = 0.07f;
        dunkIn.chassis_water_plane_valid = true;
        dunkIn.chassis_water_level_y = 1.62f;
        dunkIn.chassis_visual_world_matrix = kIdentity;
        for (int i = 0; i < 90; ++i) {
            ctrl.updateDirt(dunkIn);
        }
        const auto& ds = ctrl.dirtState();
        CHECK(ds.chassis_upper.wetness == 0.0f);            // upper olive wall/roof stays DRY!
        CHECK(ds.chassis_upper.dirt >= upperDirtBefore * 0.99f); // upper dust intact!
        CHECK(ds.chassis_rain_wetness == 0.0f);             // lagoon dunk never triggers rain wetness!
        CHECK(ds.chassis_lower.dirt < lowerDirtBefore * 0.25f);
        const std::size_t midCell = (kGZ / 2u) * kGX + (kGX / 2u);
        CHECK(ds.chassis_washed_y_xz[midCell] >= 1.59f && ds.chassis_washed_y_xz[midCell] <= 1.65f);
        CHECK(ds.chassis_wet_y_xz[midCell] >= 1.59f && ds.chassis_wet_y_xz[midCell] <= 1.65f);
        CHECK(ds.chassis_water_wetness_xz[midCell] > 0.70f);

        // Standing back up on dry land (10 C, 5 s): water evaporates at ~0.04/s while wash height persists.
        const float washedLineBeforeDry = ds.chassis_washed_y_xz[midCell];
        const float wetBeforeDry = ds.chassis_water_wetness_xz[midCell];
        offroad::physics::QuadWalkerDirtInput standDry{};
        standDry.dt = 1.0f / 60.0f;
        standDry.air_temperature_c = 10.0f;
        for (int i = 0; i < 300; ++i) {
            ctrl.updateDirt(standDry);
        }
        const auto& dsDry = ctrl.dirtState();
        CHECK(std::abs((wetBeforeDry - dsDry.chassis_water_wetness_xz[midCell]) - 0.20f) < 0.03f);
        CHECK(dsDry.chassis_washed_y_xz[midCell] == washedLineBeforeDry);
    }

    // 2. Pitched nose-up crouch (+12 deg about +X, matching video_1.mp4):
    //    Rear (+Z) sits much deeper underwater than Front (-Z); upper hull above plane stays dry.
    {
        offroad::physics::QuadWalkerController ctrl;
        ctrl.reset(kIdentity);
        const float pitchRad = 12.0f * kDegToRad;
        const float c = std::cos(pitchRad);
        const float s = std::sin(pitchRad);
        // Right-handed makeRotX(+pitch): nose (-Z) lifts UP (+Y), rear (+Z) sinks DOWN (-Y).
        const std::array<float, 16> noseUpMat{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, c,    s,    0.0f,
            0.0f, -s,   c,    0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        };
        offroad::physics::QuadWalkerDirtInput dunkPitch{};
        dunkPitch.dt = 1.0f / 60.0f;
        dunkPitch.chassis_belly_submersion_m = 0.28f;
        dunkPitch.chassis_upper_submersion_m = 0.0f;
        dunkPitch.chassis_water_plane_valid = true;
        dunkPitch.chassis_water_level_y = 1.48f;
        dunkPitch.chassis_visual_world_matrix = noseUpMat;
        for (int i = 0; i < 90; ++i) {
            ctrl.updateDirt(dunkPitch);
        }
        const auto& ds = ctrl.dirtState();
        const std::size_t frontCell = 2u * kGX + (kGX / 2u);            // z near -2.0 m (high front)
        const std::size_t rearCell = (kGZ - 3u) * kGX + (kGX / 2u);     // z near +2.0 m (deep rear)
        CHECK(ds.chassis_washed_y_xz[rearCell] > 1.80f);                // rear vents/hazard strip deep underwater
        CHECK(ds.chassis_wet_y_xz[rearCell] > 1.80f);
        CHECK(ds.chassis_water_wetness_xz[rearCell] > 0.70f);
        CHECK(ds.chassis_washed_y_xz[frontCell] < 1.25f);               // high front stays dry!
        CHECK(ds.chassis_wet_y_xz[frontCell] < 1.25f);
        CHECK(ds.chassis_water_wetness_xz[frontCell] < 0.01f);
        CHECK(ds.chassis_upper.wetness == 0.0f);                        // unsubmerged upper armor stays dry!
        CHECK(ds.chassis_rain_wetness == 0.0f);
    }

    // 3. Exposed leg drying after crouching in lagoon (~0.35 m standing foot sub, crouch >= 1.25 m):
    //    - Emerged upper leg/knee/shin dries via unified 0.04/s curve at 10 C while foot stays wet (~1.0).
    //    - Permanent wash height stays >= 1.25 m so old dirt never pops back out!
    {
        offroad::physics::QuadWalkerController ctrl;
        ctrl.reset(kIdentity);

        offroad::physics::QuadWalkerDirtInput crouchIn{};
        crouchIn.dt = 1.0f / 60.0f;
        crouchIn.air_temperature_c = 10.0f;
        crouchIn.water_submersion_m.fill(1.35f);
        for (int i = 0; i < 90; ++i) { // 1.5 s crouched in lagoon
            ctrl.updateDirt(crouchIn);
        }

        // Stand back up in the lagoon (~0.35 m standing foot submersion).
        offroad::physics::QuadWalkerDirtInput standIn{};
        standIn.dt = 1.0f / 60.0f;
        standIn.air_temperature_c = 10.0f;
        standIn.water_submersion_m.fill(0.35f);
        ctrl.updateDirt(standIn);
        {
            const auto& ds = ctrl.dirtState();
            for (std::size_t li = 0; li < 4; ++li) {
                CHECK(std::abs(ds.leg_live_sub_height_m[li] - 0.35f) < 0.02f);
                CHECK(ds.leg_wet_height_m[li] >= 1.25f);
                CHECK(ds.leg_exposed_wetness[li] > 0.95f);
                CHECK(ds.leg_washed_height_m[li] >= 1.25f);
            }
        }

        // 18 s standing still in lagoon at 10 C (no rain): exposed leg dries to ~0.28.
        for (int i = 0; i < 18 * 60; ++i) {
            ctrl.updateDirt(standIn);
        }
        {
            const auto& ds = ctrl.dirtState();
            for (std::size_t li = 0; li < 4; ++li) {
                CHECK(ds.leg_exposed_wetness[li] > 0.18f && ds.leg_exposed_wetness[li] < 0.38f);
                CHECK(ds.legs[li][3].wetness > 0.95f); // submerged foot stays wet!
                CHECK(ds.leg_washed_height_m[li] >= 1.25f); // permanent wash intact!
            }
        }

        // 10 more seconds (28 s total): exposed wetness hits 0.0 and wet_height collapses to live_sub.
        for (int i = 0; i < 10 * 60; ++i) {
            ctrl.updateDirt(standIn);
        }
        {
            const auto& ds = ctrl.dirtState();
            for (std::size_t li = 0; li < 4; ++li) {
                CHECK(ds.leg_exposed_wetness[li] == 0.0f);
                CHECK(std::abs(ds.leg_wet_height_m[li] - ds.leg_live_sub_height_m[li]) < 0.02f);
                CHECK(ds.legs[li][3].wetness > 0.95f);
                CHECK(ds.leg_washed_height_m[li] >= 1.25f);
            }
        }
    }
}

void testInvertedVCrouchUpperLegAndHipWetting() {
    using offroad::physics::QuadWalkerController;
    using offroad::physics::QuadWalkerDirtInput;
    using offroad::physics::QuadWalkerDirtState;
    using offroad::physics::QuadWalkerGeometry;
    const QuadWalkerGeometry geom{};
    const float kneeLocalY = geom.ankle_to_sole_m - geom.foot_local_offsets[0][1];
    const float hipLocalY = kneeLocalY - geom.lower_local_offsets[0][1];

    // 1. Geometry helper checks: dry/standing, inverted-V crouch (hip < water < knee), and deep merge.
    {
        // Standing in lagoon (water=0.85, knee=1.12, hip=1.48): upper/hip stays inactive (1.72).
        CHECK(QuadWalkerController::computeBentLegUpperSubmersionStartYM(0.85f, 1.12f, 1.48f, geom) == QuadWalkerDirtState::kLegMaxLocalY);
        // Inverted-V crouch (hip=0.60 < water=0.85 < knee=1.12): maps ~48% from hip toward knee.
        const float invV = QuadWalkerController::computeBentLegUpperSubmersionStartYM(0.85f, 1.12f, 0.60f, geom);
        CHECK(invV > kneeLocalY && invV < hipLocalY);
        const float expectedT = (0.85f - 0.60f) / (1.12f - 0.60f);
        CHECK(std::abs(invV - (hipLocalY - expectedT * (hipLocalY - kneeLocalY))) < 0.005f);
        // Deep submersion (knee <= water): collapses to kneeLocalY for seamless merge with bottom-up interval.
        CHECK(std::abs(QuadWalkerController::computeBentLegUpperSubmersionStartYM(1.30f, 1.12f, 0.60f, geom) - kneeLocalY) < 0.001f);
        // Bottom-up helper confirms knee stays dry (< kneeLocalY) during inverted-V crouch.
        const float bottomH = QuadWalkerController::computeBentLegWaterlineHeightM(0.85f, 0.0f, 1.12f, 0.60f, 0.0f, geom);
        CHECK(bottomH > 0.70f && bottomH < kneeLocalY - 0.15f);
    }

    // 2. Full cycle: soil legs -> inverted-V crouch in lagoon -> stand back up -> dry over ~25 s at 10 C.
    {
        QuadWalkerController ctrl;
        ctrl.reset(kIdentity);

        // Build mud on dry land first (including upper leg / knee).
        QuadWalkerDirtInput soilIn{};
        soilIn.dt = 1.0f / 60.0f;
        soilIn.air_temperature_c = 10.0f;
        soilIn.touchdown_event.fill(true);
        for (int i = 0; i < 6; ++i) {
            ctrl.updateDirt(soilIn);
        }
        const auto dirtyBefore = ctrl.dirtState();
        CHECK(dirtyBefore.leg_unwashed_dirt[0] > 0.30f);
        CHECK(dirtyBefore.legs[0][0].dirt > 0.05f);
        CHECK(dirtyBefore.legs[0][1].dirt > 0.15f);

        // Inverted-V crouch in lagoon: sole=0, water=0.85, knee=1.12 (DRY), hip=0.60 (SUBMERGED).
        const float crouchUpperStart =
            QuadWalkerController::computeBentLegUpperSubmersionStartYM(0.85f, 1.12f, 0.60f, geom);
        const float crouchLowerSub =
            QuadWalkerController::computeBentLegWaterlineHeightM(0.85f, 0.0f, 1.12f, 0.60f, 0.0f, geom);
        QuadWalkerDirtInput crouchIn{};
        crouchIn.dt = 1.0f / 60.0f;
        crouchIn.air_temperature_c = 10.0f;
        crouchIn.water_submersion_m.fill(crouchLowerSub);
        crouchIn.upper_sub_start_y_m.fill(crouchUpperStart);
        for (int i = 0; i < 90; ++i) { // 1.5 s crouched
            ctrl.updateDirt(crouchIn);
        }
        {
            const auto& ds = ctrl.dirtState();
            for (std::size_t li = 0; li < 4; ++li) {
                CHECK(std::abs(ds.leg_upper_live_sub_start_y_m[li] - crouchUpperStart) < 0.01f);
                CHECK(std::abs(ds.leg_upper_wet_start_y_m[li] - crouchUpperStart) < 0.01f);
                CHECK(std::abs(ds.leg_upper_washed_start_y_m[li] - crouchUpperStart) < 0.01f);
                CHECK(ds.leg_upper_exposed_wetness[li] > 0.95f);
                CHECK(ds.legs[li][0].wetness > 0.95f); // hip wet underwater
                CHECK(ds.legs[li][1].wetness > 0.95f); // upper leg wet underwater
                CHECK(ds.legs[li][0].dirt < dirtyBefore.legs[li][0].dirt * 0.5f); // hip washed
                CHECK(ds.legs[li][1].dirt < dirtyBefore.legs[li][1].dirt * 0.5f); // upper washed
                CHECK(ds.leg_live_sub_height_m[li] < kneeLocalY - 0.15f); // dry knee NOT falsely submerged
                CHECK(ds.leg_unwashed_dirt[li] > 0.30f); // dry knee keeps old dirt
            }
        }

        // Stand back up in lagoon: feet remain at 0.85 m, hips & upper legs emerge into dry air.
        QuadWalkerDirtInput standIn{};
        standIn.dt = 1.0f / 60.0f;
        standIn.air_temperature_c = 10.0f;
        standIn.water_submersion_m.fill(crouchLowerSub);
        // upper_sub_start_y_m defaults to kLegMaxLocalY (1.72 = inactive/emerged).
        ctrl.updateDirt(standIn);
        {
            const auto& ds = ctrl.dirtState();
            for (std::size_t li = 0; li < 4; ++li) {
                CHECK(ds.leg_upper_live_sub_start_y_m[li] == QuadWalkerDirtState::kLegMaxLocalY);
                CHECK(std::abs(ds.leg_upper_wet_start_y_m[li] - crouchUpperStart) < 0.01f);
                CHECK(ds.leg_upper_exposed_wetness[li] > 0.95f);
                CHECK(std::abs(ds.leg_upper_washed_start_y_m[li] - crouchUpperStart) < 0.01f);
            }
        }

        // 18 s standing at 10 C (dry): hip & inner upper dry along unified 0.04/s curve (~0.28).
        for (int i = 0; i < 18 * 60; ++i) {
            ctrl.updateDirt(standIn);
        }
        {
            const auto& ds = ctrl.dirtState();
            for (std::size_t li = 0; li < 4; ++li) {
                CHECK(ds.leg_upper_exposed_wetness[li] > 0.18f && ds.leg_upper_exposed_wetness[li] < 0.38f);
                CHECK(ds.legs[li][0].wetness > 0.18f && ds.legs[li][0].wetness < 0.38f);
                CHECK(ds.legs[li][1].wetness > 0.18f && ds.legs[li][1].wetness < 0.38f);
                CHECK(ds.legs[li][3].wetness > 0.95f); // submerged foot stays wet
                CHECK(std::abs(ds.leg_upper_washed_start_y_m[li] - crouchUpperStart) < 0.01f); // permanent wash intact
            }
        }

        // 10 more seconds (28 s total): upper exposed wetness hits 0.0 & collapses, permanent wash persists.
        for (int i = 0; i < 10 * 60; ++i) {
            ctrl.updateDirt(standIn);
        }
        {
            const auto& ds = ctrl.dirtState();
            for (std::size_t li = 0; li < 4; ++li) {
                CHECK(ds.leg_upper_exposed_wetness[li] == 0.0f);
                CHECK(ds.leg_upper_wet_start_y_m[li] == QuadWalkerDirtState::kLegMaxLocalY);
                CHECK(ds.legs[li][0].wetness == 0.0f);
                CHECK(ds.legs[li][1].wetness == 0.0f);
                CHECK(ds.legs[li][3].wetness > 0.95f);
                CHECK(std::abs(ds.leg_upper_washed_start_y_m[li] - crouchUpperStart) < 0.01f); // old dirt does NOT return
            }
        }
    }
}

void testSnowFootprintsAndFurrows() {
    using offroad::world::SnowAccumulationConfig;
    using offroad::world::SnowAccumulationSystem;

    // 1. Shallow snow: discrete footprints leave untouched snow between steps.
    {
        SnowAccumulationConfig cfg{};
        SnowAccumulationSystem snow(cfg);
        snow.setUniformDepthForTest(0.10f, 0.0f);

        snow.stampSnowFootprint(0.0f, 0.0f, 0.0f, -1.0f, 0.35f, 0.45f, 0.90f, 0.12f, true);
        snow.stampSnowFootprint(0.0f, -1.8f, 0.0f, -1.0f, 0.35f, 0.45f, 0.90f, 0.12f, true);

        const auto sA = snow.sampleAt(0.0f, 0.0f);
        const auto sMid = snow.sampleAt(0.0f, -0.9f);
        const auto sB = snow.sampleAt(0.0f, -1.8f);
        CHECK(sA.cleared_factor > 0.35f);
        CHECK(sA.compacted_ratio > 0.45f);
        CHECK(sB.cleared_factor > 0.35f);
        CHECK(sMid.cleared_factor == 0.0f);
        CHECK(sMid.compacted_ratio == 0.0f);
    }

    // 2. Deep snow two-pass deepening: leading pass carves partial furrow (<= 0.65);
    //    trailing pass deepens, compacts, and raises side berms up toward safe <= 0.88 ceiling.
    {
        SnowAccumulationConfig cfg{};
        SnowAccumulationSystem snow(cfg);
        snow.setUniformDepthForTest(0.50f, 0.0f);

        // Pass 1 (leading leg over fresh snow) — repeat once to ensure no single-pass self-saturation.
        snow.carveSnowFurrowSegment(0.0f, 0.0f, 0.0f, -2.0f, 0.35f, 0.85f, true, false);
        snow.carveSnowFurrowSegment(0.0f, 0.0f, 0.0f, -2.0f, 0.35f, 0.85f, true, false);
        const auto leadStart = snow.sampleAt(0.0f, -0.25f);
        const auto leadMid = snow.sampleAt(0.0f, -1.0f);
        const auto leadEnd = snow.sampleAt(0.0f, -1.9f);
        const auto leadSide = snow.sampleAt(0.54f, -1.0f);
        CHECK(leadStart.cleared_factor > 0.30f && leadStart.cleared_factor <= 0.65f);
        CHECK(leadMid.cleared_factor > 0.30f && leadMid.cleared_factor <= 0.65f);
        CHECK(leadEnd.cleared_factor > 0.30f && leadEnd.cleared_factor <= 0.65f);
        CHECK(leadSide.berm_height_m > 0.004f);

        // Pass 2 (trailing leg over disturbed furrow) deepens, compacts, and lifts side berm further.
        snow.carveSnowFurrowSegment(0.0f, 0.0f, 0.0f, -2.0f, 0.35f, 0.85f, true, true);
        const auto trailMid = snow.sampleAt(0.0f, -1.0f);
        const auto trailSide = snow.sampleAt(0.54f, -1.0f);
        std::cout << "[QuadWalker Snow2Pass] leadClear=" << leadMid.cleared_factor
                  << " trailClear=" << trailMid.cleared_factor
                  << " leadComp=" << leadMid.compacted_ratio
                  << " trailComp=" << trailMid.compacted_ratio
                  << " leadBerm=" << leadSide.berm_height_m
                  << " trailBerm=" << trailSide.berm_height_m << "\n";
        CHECK(trailMid.cleared_factor > leadMid.cleared_factor + 0.15f);
        CHECK(trailMid.cleared_factor <= 0.88f);
        CHECK(trailMid.compacted_ratio > leadMid.compacted_ratio + 0.15f);
        CHECK(trailSide.berm_height_m > leadSide.berm_height_m);

        // Trailing pass on untouched fresh snow still stays capped at leading depth (no 1-pass jump).
        snow.carveSnowFurrowSegment(6.0f, 0.0f, 6.0f, -2.0f, 0.35f, 0.85f, true, true);
        const auto freshTrail = snow.sampleAt(6.0f, -1.0f);
        CHECK(freshTrail.cleared_factor <= 0.65f);

        // Footprint two-pass check: leading <= 0.60, trailing <= 0.90.
        snow.stampSnowFootprint(-6.0f, 0.0f, 0.0f, -1.0f, 0.35f, 0.45f, 0.95f, 0.10f, true, false);
        const auto fpLead = snow.sampleAt(-6.0f, 0.0f);
        snow.stampSnowFootprint(-6.0f, 0.0f, 0.0f, -1.0f, 0.35f, 0.45f, 0.95f, 0.10f, true, true);
        const auto fpTrail = snow.sampleAt(-6.0f, 0.0f);
        CHECK(fpLead.cleared_factor > 0.35f && fpLead.cleared_factor <= 0.62f);
        CHECK(fpTrail.cleared_factor > fpLead.cleared_factor + 0.15f && fpTrail.cleared_factor <= 0.90f);
    }

    // 2b. Reverse-mode role swap in PhysicsWorld: RL/RR lead (<= 0.62) and FL/FR trail/deepen (> 0.65).
    {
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

        SnowAccumulationSystem snow{};
        snow.configure(&terrain, nullptr);
        snow.setUniformDepthForTest(0.85f, 0.0f);
        world->setSnowAccumulationSystem(&snow);

        world->setDriveTarget(-1.0f); // reverse: RL/RR lead (+Z), FL/FR trail!
        for (int i = 0; i < 240; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const auto pos = world->chassisPosition();
        float maxClearedBehind = 0.0f;
        for (float z = 0.0f; z <= pos[2] + 1.5f; z += 0.30f) {
            for (float x : {-1.05f, 1.05f}) {
                maxClearedBehind = std::max(maxClearedBehind, snow.sampleAt(x, z).cleared_factor);
            }
        }
        CHECK(pos[2] > 1.5f);
        CHECK(maxClearedBehind > 0.70f && maxClearedBehind <= 0.90f);
    }

    // 3. Stationary idle (< 0.005 m) and bare ground (<= 0.02 m) do not carve.
    {
        SnowAccumulationConfig cfg{};
        SnowAccumulationSystem snow(cfg);
        snow.setUniformDepthForTest(0.40f, 0.0f);
        snow.carveSnowFurrowSegment(2.0f, 2.0f, 2.001f, 2.001f, 0.35f, 0.90f, true);
        CHECK(snow.sampleAt(2.0f, 2.0f).cleared_factor == 0.0f);
        CHECK(snow.sampleAt(2.0f, 2.0f).compacted_ratio == 0.0f);

        snow.setUniformDepthForTest(0.015f, 0.0f);
        snow.stampSnowFootprint(2.0f, 2.0f, 0.0f, -1.0f, 0.35f, 0.45f, 1.0f, 0.2f, true);
        snow.carveSnowFurrowSegment(2.0f, 2.0f, 2.0f, 0.5f, 0.35f, 0.90f, true);
        CHECK(snow.sampleAt(2.0f, 2.0f).cleared_factor == 0.0f);
        CHECK(snow.sampleAt(2.0f, 1.2f).cleared_factor == 0.0f);
    }

    // 4. End-to-end PhysicsWorld walker walking in deep snow carves snow deformation.
    {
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

        SnowAccumulationSystem snow{};
        snow.configure(&terrain, nullptr);
        snow.setUniformDepthForTest(0.45f, 0.0f);
        world->setSnowAccumulationSystem(&snow);

        world->setDriveTarget(1.0f);
        world->setSteeringTarget(0.0f);
        for (int i = 0; i < 180; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        bool anyCleared = false;
        for (const auto& b : snow.gpuBytes()) {
            if (b > 20u) {
                anyCleared = true;
                break;
            }
        }
        CHECK(anyCleared);
    }
}

void testDeepSnowDragBellyRidgeAndDirtGate() {
    using offroad::world::SnowAccumulationSystem;
    using offroad::world::TerrainData;

    auto makeFlatTerrain = []() {
        TerrainData terrain{};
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
        return terrain;
    };

    auto runWalker = [&](float snowDepthM, bool preSoil, float& outSpeedMps, float& outPlowN, float& outBellyN, float& outDirtStart, float& outDirtEnd, float& outCenterCleared) {
        offroad::physics::PhysicsConfig pCfg{};
        pCfg.start_paused = false;
        std::string err;
        auto world = offroad::physics::PhysicsWorld::create(pCfg, err);
        CHECK(world.has_value());
        const TerrainData terrain = makeFlatTerrain();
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

        // Optional dry-land pre-soil so we verify dirt never climbs once entering deep snow.
        if (preSoil) {
            world->setDriveTarget(1.0f);
            for (int i = 0; i < 120; ++i) {
                CHECK(world->stepFixed(1.0f / 60.0f));
            }
            outDirtStart = world->walkerDiagnostics().dirt_state.legs[0][3].dirt;
        }

        SnowAccumulationSystem snow{};
        snow.configure(&terrain, nullptr);
        if (snowDepthM > 0.0f) {
            snow.setUniformDepthForTest(snowDepthM, 0.0f);
        }
        world->setSnowAccumulationSystem(&snow);

        offroad::world::TireTrackSystem tracks{};
        world->setTireTrackSystem(&tracks);

        world->setDriveTarget(1.0f);
        world->setSteeringTarget(0.0f);
        float maxPlow = 0.0f;
        float maxBelly = 0.0f;
        for (int i = 0; i < 240; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
            const auto tel = world->vehicleTelemetry();
            maxPlow = std::max(maxPlow, tel.force_budget.plow_drag_n);
            maxBelly = std::max(maxBelly, tel.force_budget.belly_drag_n);
        }
        const auto pos = world->chassisPosition();
        const auto vel = world->chassisLinearVelocity();
        outSpeedMps = std::hypot(vel[0], vel[2]);
        outPlowN = maxPlow;
        outBellyN = maxBelly;
        outDirtEnd = world->walkerDiagnostics().dirt_state.legs[0][3].dirt;
        outCenterCleared = snow.sampleAt(pos[0], pos[2]).cleared_factor;
        // Deep snow must NOT stamp floating ribbed trackMask decals onto sloped trench walls.
        if (snowDepthM > 0.15f) {
            const auto pendingDecals = tracks.consumePendingSegments();
            CHECK(pendingDecals.empty());
            // Check front-leg trench clearing is deep yet capped <= 0.90 (clean compacted snow floor).
            float maxLegCleared = 0.0f;
            for (int gz = -6; gz <= 6; ++gz) {
                for (int gx = -6; gx <= 6; ++gx) {
                    const float c = snow.sampleAt(pos[0] + static_cast<float>(gx) * 0.35f, pos[2] + static_cast<float>(gz) * 0.35f).cleared_factor;
                    maxLegCleared = std::max(maxLegCleared, c);
                }
            }
            CHECK(maxLegCleared > 0.75f && maxLegCleared <= 0.93f);
        }
        CHECK(std::isfinite(outSpeedMps));
        CHECK(std::isfinite(pos[1]));
    };

    // 1. Fresh 2.0 m snow: bogs down / stalls (v < 0.05 m/s) with high plow drag, zero dirt gain, zero trackMask decals.
    float drySpeed = 0.0f, dryPlow = 0.0f, dryBelly = 0.0f, dryD0 = 0.0f, dryD1 = 0.0f, dryC = 0.0f;
    float snowSpeed = 0.0f, snowPlow = 0.0f, snowBelly = 0.0f, snowD0 = 0.0f, snowD1 = 0.0f, snowC = 0.0f;
    float modSpeed = 0.0f, modPlow = 0.0f, modBelly = 0.0f, modD0 = 0.0f, modD1 = 0.0f, modC = 0.0f;
    runWalker(0.0f, false, drySpeed, dryPlow, dryBelly, dryD0, dryD1, dryC);
    runWalker(0.8f, false, modSpeed, modPlow, modBelly, modD0, modD1, modC);
    runWalker(2.0f, true, snowSpeed, snowPlow, snowBelly, snowD0, snowD1, snowC);

    std::cout << "[QuadWalker Snow2m] dryV=" << drySpeed << "m/s mod0.8V=" << modSpeed
              << "m/s stall2mV=" << snowSpeed << "m/s plow=" << snowPlow
              << "N belly=" << snowBelly << "N dirt=" << snowD0 << "->" << snowD1
              << " centerClear=" << snowC << "\n";

    CHECK(drySpeed > 3.2f);
    // Moderate 0.8 m snow traverses steadily (slower than dry ground).
    CHECK(modSpeed > 0.8f && modSpeed < drySpeed * 0.75f);
    // Fresh 2.0 m snow exceeds 1.20 m belly clearance -> bogs down and stalls!
    CHECK(snowSpeed < 0.05f);
    // Non-zero high leg plowing & belly resistance reported in F3 force_budget.
    CHECK(snowPlow > 1000.0f);
    CHECK(snowBelly > 1500.0f);
    // Hull compresses the central snow ridge underneath the chassis.
    CHECK(snowC > 0.30f);
    // Walking purely in clean snow does NOT increase dirt accumulation.
    CHECK(snowD1 <= snowD0 + 1.0e-4f);

    // 2. Reversing out along the cleared trench behind the stalled walker works cleanly.
    {
        offroad::physics::PhysicsConfig pCfg{};
        pCfg.start_paused = false;
        std::string err;
        auto world = offroad::physics::PhysicsWorld::create(pCfg, err);
        CHECK(world.has_value());
        const TerrainData terrain = makeFlatTerrain();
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

        SnowAccumulationSystem snow{};
        snow.configure(&terrain, nullptr);
        snow.setUniformDepthForTest(2.0f, 0.0f);
        world->setSnowAccumulationSystem(&snow);

        // Push forward into fresh 2.0 m snow -> stalls near z=0 while clearing trench behind/underneath.
        world->setDriveTarget(1.0f);
        for (int i = 0; i < 120; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const float zStalled = world->chassisPosition()[2];
        const float vFwdStalled = std::hypot(world->chassisLinearVelocity()[0], world->chassisLinearVelocity()[2]);
        CHECK(vFwdStalled < 0.05f);

        // Reverse back into the cleared ~0.84 m trench -> moves cleanly backward (+Z)!
        world->setDriveTarget(-1.0f);
        for (int i = 0; i < 120; ++i) {
            CHECK(world->stepFixed(1.0f / 60.0f));
        }
        const float zReversed = world->chassisPosition()[2];
        std::cout << "[QuadWalker SnowRev] zStalled=" << zStalled << " zReversed=" << zReversed << "\n";
        CHECK(zReversed > zStalled + 0.35f);
    }

    // 3. Smooth snow decal fade-out between 0.10 m and 0.22 m (monotonic attenuation, zero segments >= 0.22 m).
    {
        auto measureMaxDecalStrength = [&](float snowDepthM) -> float {
            offroad::physics::PhysicsConfig pCfg{};
            pCfg.start_paused = false;
            std::string err;
            auto world = offroad::physics::PhysicsWorld::create(pCfg, err);
            CHECK(world.has_value());
            const TerrainData terrain = makeFlatTerrain();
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

            SnowAccumulationSystem snow{};
            snow.configure(&terrain, nullptr);
            snow.setUniformDepthForTest(snowDepthM, 0.0f);
            world->setSnowAccumulationSystem(&snow);
            offroad::world::TireTrackSystem tracks{};
            world->setTireTrackSystem(&tracks);

            world->setDriveTarget(1.0f);
            for (int i = 0; i < 120; ++i) {
                CHECK(world->stepFixed(1.0f / 60.0f));
            }
            const auto segs = tracks.consumePendingSegments();
            float maxComp = 0.0f;
            for (const auto& s : segs) {
                maxComp = std::max(maxComp, s.compaction_intensity);
            }
            return maxComp;
        };

        const float c10 = measureMaxDecalStrength(0.10f);
        const float c14 = measureMaxDecalStrength(0.14f);
        const float c16 = measureMaxDecalStrength(0.16f);
        const float c19 = measureMaxDecalStrength(0.19f);
        const float c25 = measureMaxDecalStrength(0.25f);
        std::cout << "[QuadWalker DecalFade] d0.10=" << c10
                  << " d0.14=" << c14
                  << " d0.16=" << c16
                  << " d0.19=" << c19
                  << " d0.25=" << c25 << "\n";
        CHECK(c10 > 0.70f);
        CHECK(c14 > 0.40f && c14 < c10);
        CHECK(c16 > 0.25f && c16 < c14);
        CHECK(c19 > 0.05f && c19 < c16);
        CHECK(c25 == 0.0f);
    }
}

void testDynamicLegSnowBuildupAndShedding() {
    using offroad::physics::QuadWalkerController;
    using offroad::physics::QuadWalkerDirtInput;
    using offroad::physics::QuadWalkerDirtState;
    using offroad::physics::QuadWalkerGeometry;
    const QuadWalkerGeometry geom{};
    const float kneeLocalY = geom.ankle_to_sole_m - geom.foot_local_offsets[0][1];
    const float hipLocalY = kneeLocalY - geom.lower_local_offsets[0][1];

    // 1. Bare dry ground keeps leg_snow_pack == 0.
    {
        QuadWalkerController ctrl;
        ctrl.reset(kIdentity);
        QuadWalkerDirtInput dryIn{};
        dryIn.dt = 1.0f / 60.0f;
        dryIn.air_temperature_c = -6.0f;
        dryIn.horiz_speed_mps = 2.0f;
        for (int i = 0; i < 120; ++i) {
            ctrl.updateDirt(dryIn);
        }
        const auto& ds = ctrl.dirtState();
        for (std::size_t li = 0; li < 4; ++li) {
            CHECK(ds.leg_snow_pack[li] == 0.0f);
            CHECK(ds.leg_snow_height_m[li] == 0.0f);
        }
    }

    // 2. Deep snow wading (~0.85 m): accumulates > 0.5, leading legs >= trailing legs.
    QuadWalkerController packedCtrl;
    packedCtrl.reset(kIdentity);
    {
        QuadWalkerDirtInput wadeIn{};
        wadeIn.dt = 1.0f / 60.0f;
        wadeIn.air_temperature_c = -8.0f;
        wadeIn.horiz_speed_mps = 1.2f;
        wadeIn.snow_depth_m.fill(0.85f);
        wadeIn.snow_leg_height_m.fill(0.85f);
        wadeIn.leg_is_leading = {true, true, false, false};
        wadeIn.travel_sign = 1.0f;
        for (int i = 0; i < 120; ++i) { // 2.0 s wading forward
            packedCtrl.updateDirt(wadeIn);
        }
        const auto& ds = packedCtrl.dirtState();
        CHECK(ds.leg_snow_pack[0] >= 0.75f);
        CHECK(ds.leg_snow_pack[1] >= 0.75f);
        CHECK(ds.leg_snow_pack[0] >= ds.leg_snow_pack[2]);
        CHECK(ds.leg_snow_height_m[0] >= 0.80f);
        CHECK(ds.leg_snow_travel_sign[0] == 1.0f);
    }

    // 2b. Reversing inside a cleared trench in deep snow preserves height/pack and blends sign smoothly.
    {
        QuadWalkerController revCtrl = packedCtrl;
        const float packBefore = revCtrl.dirtState().leg_snow_pack[0];
        const float heightBefore = revCtrl.dirtState().leg_snow_height_m[0];
        QuadWalkerDirtInput revIn{};
        revIn.dt = 1.0f / 60.0f;
        revIn.air_temperature_c = -8.0f;
        revIn.horiz_speed_mps = 1.0f;
        revIn.snow_depth_m.fill(0.85f);       // global snow is still deep!
        revIn.snow_leg_height_m.fill(0.15f);  // lowered trench bottom
        revIn.leg_is_leading = {false, false, true, true};
        revIn.travel_sign = -1.0f;
        for (int i = 0; i < 15; ++i) { // 0.25 s reversing: sign must NOT snap instantly to -1.0
            revCtrl.updateDirt(revIn);
        }
        const auto& ds = revCtrl.dirtState();
        CHECK(ds.leg_snow_pack[0] >= packBefore);
        CHECK(ds.leg_snow_height_m[0] >= heightBefore);
        CHECK(ds.leg_snow_travel_sign[0] < 1.0f && ds.leg_snow_travel_sign[0] > -0.95f);
    }

    // 3. Freezing idle air preserves packed snow.
    {
        const float before = packedCtrl.dirtState().leg_snow_pack[0];
        QuadWalkerDirtInput idleCold{};
        idleCold.dt = 1.0f / 60.0f;
        idleCold.air_temperature_c = -8.0f;
        idleCold.horiz_speed_mps = 0.0f;
        for (int i = 0; i < 300; ++i) { // 5 s idle in sub-zero air
            packedCtrl.updateDirt(idleCold);
        }
        CHECK(std::abs(packedCtrl.dirtState().leg_snow_pack[0] - before) < 1.0e-4f);
    }

    // 4. Walking on bare ground sheds packed snow gradually.
    {
        QuadWalkerController shedCtrl = packedCtrl;
        const float before = shedCtrl.dirtState().leg_snow_pack[0];
        QuadWalkerDirtInput bareWalk{};
        bareWalk.dt = 1.0f / 60.0f;
        bareWalk.air_temperature_c = -6.0f;
        bareWalk.horiz_speed_mps = 2.5f;
        for (int i = 0; i < 180; ++i) { // 3 s on dry bare ground
            shedCtrl.updateDirt(bareWalk);
        }
        const float after = shedCtrl.dirtState().leg_snow_pack[0];
        CHECK(after < before - 0.30f);
    }

    // 5. Lagoon water melts/washes packed snow off rapidly.
    {
        QuadWalkerController wetCtrl = packedCtrl;
        QuadWalkerDirtInput waterIn{};
        waterIn.dt = 1.0f / 60.0f;
        waterIn.air_temperature_c = -2.0f;
        waterIn.water_submersion_m.fill(0.45f);
        for (int i = 0; i < 60; ++i) { // 1 s in water
            wetCtrl.updateDirt(waterIn);
        }
        CHECK(wetCtrl.dirtState().leg_snow_pack[0] == 0.0f);
        CHECK(wetCtrl.dirtState().leg_snow_height_m[0] == 0.0f);
    }

    // 6. Warm air (> 0 C) melts packed snow off.
    {
        QuadWalkerController warmCtrl = packedCtrl;
        const float before = warmCtrl.dirtState().leg_snow_pack[0];
        QuadWalkerDirtInput warmIn{};
        warmIn.dt = 1.0f / 60.0f;
        warmIn.air_temperature_c = 10.0f;
        for (int i = 0; i < 180; ++i) { // 3 s at 10 C
            warmCtrl.updateDirt(warmIn);
        }
        CHECK(warmCtrl.dirtState().leg_snow_pack[0] < before - 0.50f);
    }

    // 7. Crouch (X) in deep snow coats submerged hip & upper-leg region.
    {
        QuadWalkerController crouchCtrl;
        crouchCtrl.reset(kIdentity);
        const float upperSnowStart =
            QuadWalkerController::computeBentLegUpperSubmersionStartYM(0.85f, 1.12f, 0.60f, geom);
        QuadWalkerDirtInput crouchSnow{};
        crouchSnow.dt = 1.0f / 60.0f;
        crouchSnow.air_temperature_c = -8.0f;
        crouchSnow.horiz_speed_mps = 0.0f;
        crouchSnow.crouch_in_snow = true;
        crouchSnow.snow_depth_m.fill(0.85f);
        crouchSnow.snow_leg_height_m.fill(0.85f);
        crouchSnow.snow_upper_start_y_m.fill(upperSnowStart);
        for (int i = 0; i < 180; ++i) { // 3 s crouched in deep snow
            crouchCtrl.updateDirt(crouchSnow);
        }
        const auto& ds = crouchCtrl.dirtState();
        CHECK(ds.leg_snow_pack[0] > 0.45f);
        CHECK(ds.leg_upper_snow_start_y_m[0] < hipLocalY);
        CHECK(ds.leg_upper_snow_start_y_m[0] > kneeLocalY);
        CHECK(ds.leg_snow_height_m[0] >= 0.80f);
    }
}

void testChassisSnowSplashesAndDusting() {
    using offroad::physics::QuadWalkerController;
    using offroad::physics::QuadWalkerDirtInput;

    // 1. Bare dry ground keeps chassis_snow_splash == 0.0 and fall_coat == 0.0.
    {
        QuadWalkerController ctrl;
        ctrl.reset(kIdentity);
        QuadWalkerDirtInput dryIn{};
        dryIn.dt = 1.0f / 60.0f;
        dryIn.air_temperature_c = -6.0f;
        dryIn.horiz_speed_mps = 2.0f;
        for (int i = 0; i < 120; ++i) {
            ctrl.updateDirt(dryIn);
        }
        const auto& ds = ctrl.dirtState();
        CHECK(ds.chassis_snow_splash == 0.0f);
        CHECK(ds.chassis_snow_height_m == 0.0f);
        CHECK(ds.chassis_snow_fall_coat == 0.0f);
    }

    // 2. Deep snow wading + belly plowing raises splash & height above belly level (~1.20 m).
    QuadWalkerController plowCtrl;
    plowCtrl.reset(kIdentity);
    {
        QuadWalkerDirtInput plowIn{};
        plowIn.dt = 1.0f / 60.0f;
        plowIn.air_temperature_c = -8.0f;
        plowIn.horiz_speed_mps = 1.2f;
        plowIn.snow_depth_m.fill(0.95f);
        plowIn.chassis_global_snow_depth_m = 0.95f;
        plowIn.chassis_snow_belly_depth_m = 0.35f;
        plowIn.travel_sign = 1.0f;
        for (int i = 0; i < 150; ++i) { // 2.5 s wading & belly plowing
            plowCtrl.updateDirt(plowIn);
        }
        const auto& ds = plowCtrl.dirtState();
        CHECK(ds.chassis_snow_splash > 0.65f);
        CHECK(ds.chassis_snow_height_m > 1.55f);
        CHECK(ds.chassis_snow_travel_sign == 1.0f);
    }

    // 3. Crouch (X) in deep snow accelerates lower-hull/skirt splash buildup.
    {
        QuadWalkerController crouchCtrl;
        crouchCtrl.reset(kIdentity);
        QuadWalkerDirtInput crouchIn{};
        crouchIn.dt = 1.0f / 60.0f;
        crouchIn.air_temperature_c = -8.0f;
        crouchIn.horiz_speed_mps = 0.0f;
        crouchIn.crouch_in_snow = true;
        crouchIn.snow_depth_m.fill(0.85f);
        crouchIn.chassis_global_snow_depth_m = 0.85f;
        crouchIn.chassis_snow_belly_depth_m = 0.45f;
        for (int i = 0; i < 120; ++i) { // 2 s crouched in deep snow
            crouchCtrl.updateDirt(crouchIn);
        }
        CHECK(crouchCtrl.dirtState().chassis_snow_splash > 0.45f);
        CHECK(crouchCtrl.dirtState().chassis_snow_height_m > 1.65f);
    }

    // 4. Falling-snow dusting builds up even while stationary on bare or snowy ground.
    QuadWalkerController snowFallCtrl;
    snowFallCtrl.reset(kIdentity);
    {
        QuadWalkerDirtInput fallIn{};
        fallIn.dt = 1.0f / 60.0f;
        fallIn.air_temperature_c = -6.0f;
        fallIn.horiz_speed_mps = 0.0f;
        fallIn.snow_fall_rate = 1.0f;
        for (int i = 0; i < 180; ++i) { // 3 s stationary in heavy snowfall
            snowFallCtrl.updateDirt(fallIn);
        }
        CHECK(snowFallCtrl.dirtState().chassis_snow_fall_coat > 0.35f);
    }

    // 5. Reversing inside a cleared trench in deep snow preserves splash/height & blends sign smoothly.
    {
        QuadWalkerController revCtrl = plowCtrl;
        const float splashBefore = revCtrl.dirtState().chassis_snow_splash;
        const float heightBefore = revCtrl.dirtState().chassis_snow_height_m;
        QuadWalkerDirtInput revIn{};
        revIn.dt = 1.0f / 60.0f;
        revIn.air_temperature_c = -8.0f;
        revIn.horiz_speed_mps = 1.0f;
        revIn.snow_depth_m.fill(0.95f);
        revIn.chassis_global_snow_depth_m = 0.95f;
        revIn.chassis_snow_belly_depth_m = 0.0f; // cleared belly trench
        revIn.travel_sign = -1.0f;
        for (int i = 0; i < 15; ++i) { // 0.25 s reversing
            revCtrl.updateDirt(revIn);
        }
        const auto& ds = revCtrl.dirtState();
        CHECK(ds.chassis_snow_splash >= splashBefore);
        CHECK(ds.chassis_snow_height_m >= heightBefore);
        CHECK(ds.chassis_snow_travel_sign < 1.0f && ds.chassis_snow_travel_sign > -0.95f);
    }

    // 6. Freezing idle preserves; water melts rapidly; warm air melts; bare dry ground sheds slowly.
    {
        QuadWalkerController idleCtrl = plowCtrl;
        idleCtrl.dirtState(); // sanity
        const float beforeIdle = idleCtrl.dirtState().chassis_snow_splash;
        QuadWalkerDirtInput idleCold{};
        idleCold.dt = 1.0f / 60.0f;
        idleCold.air_temperature_c = -8.0f;
        idleCold.horiz_speed_mps = 0.0f;
        for (int i = 0; i < 240; ++i) {
            idleCtrl.updateDirt(idleCold);
        }
        CHECK(std::abs(idleCtrl.dirtState().chassis_snow_splash - beforeIdle) < 1.0e-4f);

        QuadWalkerController waterCtrl = plowCtrl;
        QuadWalkerDirtInput waterIn{};
        waterIn.dt = 1.0f / 60.0f;
        waterIn.air_temperature_c = -2.0f;
        waterIn.chassis_belly_submersion_m = 0.40f;
        for (int i = 0; i < 60; ++i) {
            waterCtrl.updateDirt(waterIn);
        }
        CHECK(waterCtrl.dirtState().chassis_snow_splash == 0.0f);
        CHECK(waterCtrl.dirtState().chassis_snow_height_m == 0.0f);

        QuadWalkerController warmCtrl = plowCtrl;
        const float beforeWarm = warmCtrl.dirtState().chassis_snow_splash;
        QuadWalkerDirtInput warmIn{};
        warmIn.dt = 1.0f / 60.0f;
        warmIn.air_temperature_c = 10.0f;
        for (int i = 0; i < 180; ++i) {
            warmCtrl.updateDirt(warmIn);
        }
        CHECK(warmCtrl.dirtState().chassis_snow_splash < beforeWarm - 0.50f);

        QuadWalkerController bareCtrl = plowCtrl;
        const float beforeBare = bareCtrl.dirtState().chassis_snow_splash;
        QuadWalkerDirtInput bareWalk{};
        bareWalk.dt = 1.0f / 60.0f;
        bareWalk.air_temperature_c = -6.0f;
        bareWalk.horiz_speed_mps = 2.5f;
        bareWalk.chassis_global_snow_depth_m = 0.0f;
        for (int i = 0; i < 180; ++i) {
            bareCtrl.updateDirt(bareWalk);
        }
        CHECK(bareCtrl.dirtState().chassis_snow_splash < beforeBare - 0.15f);
    }
}

} // namespace

int main() {
    testRestPoseIkZeroDeltaAndXStance();
    testDiagonalTrotGaitAndSwingArc();
    testPhysicsWorldWalkerStabilityAndDrive();
    testFootprintsAndWaterImpulses();
    testDirtAccumulationAndWashOff();
    testCompositeMassAndVmcDynamics();
    testCrouchLocksAndLowRange();
    testLagoonIceSupportAndBreaking();
    testPerLegFreezeBreakoutAndBellyLock();
    testTiltedWaterlineChassisWetting();
    testInvertedVCrouchUpperLegAndHipWetting();
    testSnowFootprintsAndFurrows();
    testDeepSnowDragBellyRidgeAndDirtGate();
    testDynamicLegSnowBuildupAndShedding();
    testChassisSnowSplashesAndDusting();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All QuadWalker tests passed.\n";
    return 0;
}
