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

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All QuadWalker tests passed.\n";
    return 0;
}
