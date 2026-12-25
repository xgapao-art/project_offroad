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

} // namespace

int main() {
    testRestPoseIkZeroDeltaAndXStance();
    testDiagonalTrotGaitAndSwingArc();
    testPhysicsWorldWalkerStabilityAndDrive();
    testFootprintsAndWaterImpulses();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All QuadWalker tests passed.\n";
    return 0;
}
