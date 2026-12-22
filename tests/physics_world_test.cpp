#include "physics/PhysicsWorld.hpp"
#include "world/ProceduralBoulder.hpp"
#include "world/TerrainGenerator.hpp"

#include <cmath>
#include <iostream>
#include <string>

using namespace offroad::physics;
using namespace offroad::world;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

void testLifecycleAndValidation() {
    std::string error;

    // Invalid config rejected
    {
        PhysicsConfig bad{};
        bad.fixed_timestep_seconds = 0.0f;
        CHECK(!PhysicsWorld::create(bad, error).has_value());
        CHECK(!error.empty());
    }

    // Sequential create/destroy verifies Jolt runtime refcounting
    for (int i = 0; i < 2; ++i) {
        auto world = PhysicsWorld::create(PhysicsConfig{}, error);
        CHECK(world.has_value());
        CHECK(error.empty());
        CHECK(!world->hasTerrainCollider());
        CHECK(!world->hasChassisBody());

        TerrainData invalidTerrain{};
        CHECK(!world->createTerrainCollider(invalidTerrain, error));

        ChassisBodyConfig badChassis{};
        badChassis.mass_kg = -10.0f;
        CHECK(!world->createChassisBody(badChassis, error));
    }
}

void testChassisFallsAndRestsOnTerrain() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    CHECK(world->isPaused());
    world->setPaused(false);

    TerrainConfig terrainCfg{};
    terrainCfg.seed = 1337;
    auto terrain = generateTestTerrain(terrainCfg, error);
    CHECK(terrain.has_value());
    CHECK(world->createTerrainCollider(*terrain, error));
    CHECK(world->hasTerrainCollider());

    constexpr float kX = 6.0f;
    constexpr float kZ = 4.0f;
    const float terrainY = terrain->sampleHeight(kX, kZ);

    ChassisBodyConfig chassis{};
    chassis.center_offset_y = chassis.half_extents[1];
    chassis.initial_position = {kX, terrainY + 2.0f, kZ};
    CHECK(world->createChassisBody(chassis, error));
    CHECK(world->hasChassisBody());

    const float startY = world->chassisPosition()[1];
    CHECK(std::abs(startY - (terrainY + 2.0f)) < 1e-3f);

    // Step 2.5 seconds at 60 Hz; chassis must fall and come to rest on terrain without tunnelling.
    for (int step = 0; step < 150; ++step) {
        const auto res = world->stepFrame(1.0f / 60.0f);
        CHECK(res.step_succeeded);
        CHECK(res.substeps_executed == 1);
    }

    const auto pos = world->chassisPosition();
    const auto mat = world->chassisWorldMatrix();
    const float expectedRestY = terrain->sampleHeight(pos[0], pos[2]);

    // Check no tunnelling and close contact with terrain surface
    CHECK(pos[1] >= expectedRestY - 0.15f);
    CHECK(pos[1] < startY - 1.0f);
    CHECK(std::abs(mat[12] - pos[0]) < 1e-4f);
    CHECK(std::abs(mat[13] - pos[1]) < 1e-4f);
    CHECK(std::abs(mat[14] - pos[2]) < 1e-4f);
}

void testFixedTimestepAccumulatorAndSpikeClamping() {
    std::string error;
    PhysicsConfig cfg{};
    cfg.fixed_timestep_seconds = 1.0f / 60.0f;
    cfg.max_frame_delta_seconds = 0.25f;
    cfg.max_substeps_per_frame = 8;

    auto world = PhysicsWorld::create(cfg, error);
    CHECK(world.has_value());
    world->setPaused(false);

    // Small delta < fixedDt accumulates without stepping
    const auto smallRes = world->stepFrame(0.005f);
    CHECK(smallRes.step_succeeded);
    CHECK(smallRes.substeps_executed == 0);
    CHECK(std::abs(world->accumulatorSeconds() - 0.005f) < 1e-5f);

    // Huge frame spike is clamped and capped at max_substeps_per_frame
    const auto spikeRes = world->stepFrame(10.0f);
    CHECK(spikeRes.step_succeeded);
    CHECK(spikeRes.clamped_delta_seconds == cfg.max_frame_delta_seconds);
    CHECK(spikeRes.substeps_executed <= cfg.max_substeps_per_frame);
}

void testVehicleConstraintSuspensionAndSettling() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    CHECK(world->isPaused());
    world->setPaused(false);

    // Flat terrain at Y = 0
    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 33;
    flatCfg.sample_count_z = 33;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -16.0f;
    flatCfg.origin_z = -16.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(33u * 33u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 1.5f, 0.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));
    CHECK(world->hasVehicleConstraint());
    CHECK(world->wheelCount() == 4);

    // Step 3.0 seconds at 60 Hz: vehicle falls, suspension compresses, and chassis settles stably
    for (int step = 0; step < 180; ++step) {
        const auto res = world->stepFrame(1.0f / 60.0f);
        CHECK(res.step_succeeded);
    }

    const auto chassisPos = world->chassisPosition();
    const auto chassisVel = world->chassisLinearVelocity();
    const auto chassisMat = world->chassisWorldMatrix();

    // Settled near neutral ride height (Y ~ 0.0 m) without tunnelling or bouncing
    CHECK(chassisPos[1] > -0.25f && chassisPos[1] < 0.25f);
    CHECK(std::abs(chassisVel[1]) < 0.05f);
    for (float v : chassisMat) {
        CHECK(std::isfinite(v));
    }

    for (std::size_t w = 0; w < 4; ++w) {
        CHECK(world->wheelHasContact(w));
        const float suspLen = world->wheelSuspensionLength(w);
        CHECK(suspLen >= vehCfg.wheels[w].suspension_min_length);
        CHECK(suspLen < vehCfg.wheels[w].suspension_max_length);

        const auto wMat = world->wheelWorldMatrix(w);
        for (float v : wMat) {
            CHECK(std::isfinite(v));
        }
        // Wheel center Y should rest near wheel radius (0.389 m) above flat Y=0 terrain
        CHECK(wMat[13] > 0.25f && wMat[13] < 0.55f);
    }
}

void testPauseAndResumeBehavior() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    // Must start PAUSED by default
    CHECK(world->isPaused());

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 33;
    flatCfg.sample_count_z = 33;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -16.0f;
    flatCfg.origin_z = -16.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(33u * 33u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 1.5f, 0.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));

    const auto spawnPos = world->chassisPosition();
    const auto spawnWheelMat = world->wheelWorldMatrix(0);

    // Stepping while paused must not advance simulation or accumulate delta time
    for (int i = 0; i < 60; ++i) {
        const auto res = world->stepFrame(1.0f / 60.0f);
        CHECK(res.step_succeeded);
        CHECK(res.substeps_executed == 0);
        CHECK(res.clamped_delta_seconds == 0.0f);
    }
    CHECK(world->accumulatorSeconds() == 0.0f);
    CHECK(std::abs(world->chassisPosition()[1] - spawnPos[1]) < 1e-6f);
    CHECK(std::abs(world->chassisLinearVelocity()[1]) < 1e-6f);
    CHECK(std::abs(world->wheelWorldMatrix(0)[13] - spawnWheelMat[13]) < 1e-6f);

    // Toggle to RUNNING: accumulator starts clean (no catch-up) and gravity acts
    world->togglePaused();
    CHECK(!world->isPaused());
    CHECK(world->accumulatorSeconds() == 0.0f);

    const auto smallRes = world->stepFrame(0.005f);
    CHECK(smallRes.step_succeeded);
    CHECK(smallRes.substeps_executed == 0);
    CHECK(std::abs(world->accumulatorSeconds() - 0.005f) < 1e-5f);

    for (int i = 0; i < 15; ++i) {
        const auto res = world->stepFrame(1.0f / 60.0f);
        CHECK(res.step_succeeded);
    }
    const auto midFallPos = world->chassisPosition();
    const auto midFallVel = world->chassisLinearVelocity();
    CHECK(midFallPos[1] < spawnPos[1] - 0.05f);
    CHECK(midFallVel[1] < -0.5f);

    // Pause mid-fall: exact state is preserved across further elapsed wall-clock frames
    world->togglePaused();
    CHECK(world->isPaused());
    for (int i = 0; i < 30; ++i) {
        const auto res = world->stepFrame(0.1f);
        CHECK(res.step_succeeded);
        CHECK(res.substeps_executed == 0);
    }
    CHECK(world->accumulatorSeconds() == 0.0f);
    CHECK(std::abs(world->chassisPosition()[1] - midFallPos[1]) < 1e-6f);
    CHECK(std::abs(world->chassisLinearVelocity()[1] - midFallVel[1]) < 1e-6f);

    // Resume again: accumulator starts at 0.0f cleanly
    world->setPaused(false);
    CHECK(!world->isPaused());
    CHECK(world->accumulatorSeconds() == 0.0f);
}

void testVehicleTelemetryReadOnlyAndPauseFreeze() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 33;
    flatCfg.sample_count_z = 33;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -16.0f;
    flatCfg.origin_z = -16.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(33u * 33u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 1.5f, 0.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));

    const auto initialTel = world->vehicleTelemetry();
    CHECK(initialTel.valid);
    CHECK(std::string_view(initialTel.wheels[0].label) == "FL");
    CHECK(std::string_view(initialTel.wheels[1].label) == "FR");
    CHECK(std::string_view(initialTel.wheels[2].label) == "RL");
    CHECK(std::string_view(initialTel.wheels[3].label) == "RR");
    for (const auto& w : initialTel.wheels) {
        CHECK(std::isfinite(w.suspension_length_m));
        CHECK(std::isfinite(w.compression_norm));
        CHECK(w.compression_norm >= 0.0f && w.compression_norm <= 1.0f);
        CHECK(std::isfinite(w.suspension_velocity_mps));
        CHECK(std::isfinite(w.spring_force_n));
        CHECK(!w.has_contact);
    }

    // Unpause and settle onto flat terrain at y = 0.0
    world->setPaused(false);
    for (int i = 0; i < 90; ++i) {
        const auto res = world->stepFrame(1.0f / 60.0f);
        CHECK(res.step_succeeded);
    }

    const auto settledTel = world->vehicleTelemetry();
    CHECK(settledTel.valid);
    CHECK(std::isfinite(settledTel.chassis_vertical_velocity_mps));
    CHECK(std::isfinite(settledTel.chassis_pitch_deg));
    CHECK(std::isfinite(settledTel.chassis_roll_deg));
    CHECK(std::abs(settledTel.chassis_pitch_deg) < 5.0f);
    CHECK(std::abs(settledTel.chassis_roll_deg) < 5.0f);

    for (const auto& w : settledTel.wheels) {
        CHECK(w.has_contact);
        CHECK(std::isfinite(w.suspension_length_m));
        CHECK(w.compression_norm > 0.0f && w.compression_norm <= 1.0f);
        CHECK(std::isfinite(w.suspension_velocity_mps));
        CHECK(std::isfinite(w.spring_force_n));
        CHECK(w.spring_force_n > 0.0f);
        CHECK(std::abs(w.contact_point_world[1]) < 0.05f);
        CHECK(w.contact_normal_world[1] > 0.99f);
    }

    // Pause and verify telemetry values freeze and read-only calls do not mutate state
    world->setPaused(true);
    const auto frozenBefore = world->vehicleTelemetry();
    const auto posBefore = world->chassisPosition();

    for (int i = 0; i < 20; ++i) {
        const auto res = world->stepFrame(1.0f / 60.0f);
        CHECK(res.step_succeeded);
        CHECK(res.substeps_executed == 0);
    }

    const auto frozenAfter = world->vehicleTelemetry();
    const auto posAfter = world->chassisPosition();
    CHECK(std::abs(posAfter[1] - posBefore[1]) < 1e-6f);
    CHECK(std::abs(frozenAfter.chassis_vertical_velocity_mps - frozenBefore.chassis_vertical_velocity_mps) < 1e-6f);
    CHECK(std::abs(frozenAfter.chassis_pitch_deg - frozenBefore.chassis_pitch_deg) < 1e-6f);
    CHECK(std::abs(frozenAfter.chassis_roll_deg - frozenBefore.chassis_roll_deg) < 1e-6f);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(frozenAfter.wheels[i].has_contact == frozenBefore.wheels[i].has_contact);
        CHECK(std::abs(frozenAfter.wheels[i].suspension_length_m - frozenBefore.wheels[i].suspension_length_m) < 1e-6f);
        CHECK(std::abs(frozenAfter.wheels[i].compression_norm - frozenBefore.wheels[i].compression_norm) < 1e-6f);
        CHECK(std::abs(frozenAfter.wheels[i].suspension_velocity_mps - frozenBefore.wheels[i].suspension_velocity_mps) < 1e-6f);
        CHECK(std::abs(frozenAfter.wheels[i].spring_force_n - frozenBefore.wheels[i].spring_force_n) < 1e-6f);
    }
}

void testFrontWheelSteering() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 33;
    flatCfg.sample_count_z = 33;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -16.0f;
    flatCfg.origin_z = -16.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(33u * 33u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 0.2f, 0.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));
    world->setPaused(false);

    // 1. Neutral input leaves front wheels straight
    for (int i = 0; i < 30; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto neutralTel = world->vehicleTelemetry();
    CHECK(std::abs(neutralTel.steering_input) < 1e-5f);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::abs(neutralTel.wheels[static_cast<std::size_t>(i)].steer_angle_deg) < 1e-4f);
    }

    // 2. Left input (-1) ramps smoothly at 1.5/s and turns both front wheels left (+steer_angle_deg, wheel -Z forward world X < 0)
    world->setSteeringTarget(-1.0f);
    for (int i = 0; i < 12; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto midLeftTel = world->vehicleTelemetry();
    CHECK(std::abs(midLeftTel.steering_input - (-0.30f)) < 1e-3f);

    for (int i = 0; i < 33; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto leftTel = world->vehicleTelemetry();
    CHECK(std::abs(leftTel.steering_input - (-1.0f)) < 1e-4f);
    CHECK(leftTel.wheels[0].steer_angle_deg > 29.0f && leftTel.wheels[0].steer_angle_deg <= 30.01f);
    CHECK(leftTel.wheels[1].steer_angle_deg > 29.0f && leftTel.wheels[1].steer_angle_deg <= 30.01f);
    CHECK(-world->wheelWorldMatrix(0)[8] < -0.45f);
    CHECK(-world->wheelWorldMatrix(1)[8] < -0.45f);
    // 4. Rear wheels stay unsteered
    CHECK(std::abs(leftTel.wheels[2].steer_angle_deg) < 1e-4f);
    CHECK(std::abs(leftTel.wheels[3].steer_angle_deg) < 1e-4f);

    // 3. Right input (+1) returns toward 0 at 2.0/s then rises to +1 at 1.5/s (total ~1.167s -> 75 steps)
    world->setSteeringTarget(1.0f);
    for (int i = 0; i < 75; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto rightTel = world->vehicleTelemetry();
    CHECK(std::abs(rightTel.steering_input - 1.0f) < 1e-4f);
    CHECK(rightTel.wheels[0].steer_angle_deg < -29.0f && rightTel.wheels[0].steer_angle_deg >= -30.01f);
    CHECK(rightTel.wheels[1].steer_angle_deg < -29.0f && rightTel.wheels[1].steer_angle_deg >= -30.01f);
    CHECK(-world->wheelWorldMatrix(0)[8] > 0.45f);
    CHECK(-world->wheelWorldMatrix(1)[8] > 0.45f);
    CHECK(std::abs(rightTel.wheels[2].steer_angle_deg) < 1e-4f);
    CHECK(std::abs(rightTel.wheels[3].steer_angle_deg) < 1e-4f);

    // 6. Out-of-range steering input is clamped and angle never exceeds configured limit
    world->setSteeringTarget(5.0f);
    for (int i = 0; i < 15; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto clampedTel = world->vehicleTelemetry();
    CHECK(std::abs(clampedTel.steering_input - 1.0f) < 1e-4f);
    CHECK(std::abs(clampedTel.wheels[0].steer_angle_deg) <= 30.01f);
    CHECK(std::abs(clampedTel.wheels[1].steer_angle_deg) <= 30.01f);

    // 5. Releasing input returns steering smoothly at 2.0/s to neutral
    world->setSteeringTarget(0.0f);
    for (int i = 0; i < 15; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto midReturnTel = world->vehicleTelemetry();
    CHECK(std::abs(midReturnTel.steering_input - 0.50f) < 1e-3f);
    for (int i = 0; i < 20; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto returnedTel = world->vehicleTelemetry();
    CHECK(std::abs(returnedTel.steering_input) < 1e-4f);
    CHECK(std::abs(returnedTel.wheels[0].steer_angle_deg) < 1e-3f);
    CHECK(std::abs(returnedTel.wheels[1].steer_angle_deg) < 1e-3f);

    // 7. While paused, physical steering angle does not change
    world->setPaused(true);
    const auto pausedBefore = world->vehicleTelemetry();
    world->setSteeringTarget(-1.0f);
    for (int i = 0; i < 20; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto pausedAfter = world->vehicleTelemetry();
    CHECK(std::abs(pausedAfter.steering_input - pausedBefore.steering_input) < 1e-6f);
    CHECK(std::abs(pausedAfter.wheels[0].steer_angle_deg - pausedBefore.wheels[0].steer_angle_deg) < 1e-6f);

    // 8. Time-independence of smooth steering ramp across different step sizes
    auto worldA = PhysicsWorld::create(PhysicsConfig{}, error);
    auto worldB = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(worldA.has_value() && worldB.has_value());
    CHECK(worldA->createTerrainCollider(flatTerrain, error));
    CHECK(worldB->createTerrainCollider(flatTerrain, error));
    CHECK(worldA->createSuspendedVehicle(vehCfg, error));
    CHECK(worldB->createSuspendedVehicle(vehCfg, error));
    worldA->setPaused(false);
    worldB->setPaused(false);
    worldA->setSteeringTarget(1.0f);
    worldB->setSteeringTarget(1.0f);

    for (int i = 0; i < 6; ++i) {
        CHECK(worldA->stepFixed(1.0f / 60.0f));
    }
    for (int i = 0; i < 12; ++i) {
        CHECK(worldB->stepFixed(1.0f / 120.0f));
    }
    const auto telA = worldA->vehicleTelemetry();
    const auto telB = worldB->vehicleTelemetry();
    CHECK(std::abs(telA.steering_input - telB.steering_input) < 1e-4f);
    CHECK(std::abs(telA.wheels[0].steer_angle_deg - telB.wheels[0].steer_angle_deg) < 1e-2f);
}

void testPreSimulationVehiclePlacement() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 33;
    flatCfg.sample_count_z = 33;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -16.0f;
    flatCfg.origin_z = -16.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(33u * 33u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 1.0f, 0.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));
    CHECK(world->isPaused());
    CHECK(!world->hasStartedSimulation());
    CHECK(world->isPlacementModeActive());
    CHECK(std::abs(world->preSimulationMoveSpeedMps() - 6.0f) < 1e-6f);

    const auto startPos = world->chassisPosition();
    std::array<std::array<float, 16>, 4> startWheels{};
    for (std::size_t i = 0; i < 4; ++i) {
        startWheels[i] = world->wheelWorldMatrix(i);
    }

    // 2, 3, 4. Translate along X, Y, Z
    CHECK(world->translateVehiclePreSimulation({1.5f, 0.0f, 0.0f}));
    CHECK(world->translateVehiclePreSimulation({0.0f, 0.75f, 0.0f}));
    CHECK(world->translateVehiclePreSimulation({0.0f, 0.0f, -2.25f}));

    const auto movedPos = world->chassisPosition();
    CHECK(std::abs(movedPos[0] - (startPos[0] + 1.5f)) < 1e-5f);
    CHECK(std::abs(movedPos[1] - (startPos[1] + 0.75f)) < 1e-5f);
    CHECK(std::abs(movedPos[2] - (startPos[2] - 2.25f)) < 1e-5f);

    // 5. Orientation preserved (identity rotation basis)
    const auto movedChassisMat = world->chassisWorldMatrix();
    CHECK(std::abs(movedChassisMat[0] - 1.0f) < 1e-5f);
    CHECK(std::abs(movedChassisMat[5] - 1.0f) < 1e-5f);
    CHECK(std::abs(movedChassisMat[10] - 1.0f) < 1e-5f);
    CHECK(std::abs(movedChassisMat[1]) < 1e-5f && std::abs(movedChassisMat[2]) < 1e-5f);

    // 6. Velocities zeroed
    const auto vel = world->chassisLinearVelocity();
    CHECK(std::abs(vel[0]) < 1e-6f && std::abs(vel[1]) < 1e-6f && std::abs(vel[2]) < 1e-6f);

    // 7. Chassis and all 4 wheels synchronized
    for (std::size_t i = 0; i < 4; ++i) {
        const auto wMat = world->wheelWorldMatrix(i);
        CHECK(std::abs(wMat[12] - (startWheels[i][12] + 1.5f)) < 1e-5f);
        CHECK(std::abs(wMat[13] - (startWheels[i][13] + 0.75f)) < 1e-5f);
        CHECK(std::abs(wMat[14] - (startWheels[i][14] - 2.25f)) < 1e-5f);
    }

    // 8. Cannot move after first simulation start, even if paused again
    world->setPaused(false);
    CHECK(world->hasStartedSimulation());
    CHECK(!world->isPlacementModeActive());
    CHECK(!world->translateVehiclePreSimulation({1.0f, 0.0f, 0.0f}));

    CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    world->setPaused(true);
    CHECK(!world->isPlacementModeActive());
    world->setPlacementModeActive(true);
    CHECK(!world->isPlacementModeActive());
    CHECK(!world->translateVehiclePreSimulation({1.0f, 0.0f, 0.0f}));

    // 9. Time-independence of placement speed across different frame delta times
    auto worldA = PhysicsWorld::create(PhysicsConfig{}, error);
    auto worldB = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(worldA.has_value() && worldB.has_value());
    CHECK(worldA->createTerrainCollider(flatTerrain, error));
    CHECK(worldB->createTerrainCollider(flatTerrain, error));
    CHECK(worldA->createSuspendedVehicle(vehCfg, error));
    CHECK(worldB->createSuspendedVehicle(vehCfg, error));

    const float speedA = worldA->preSimulationMoveSpeedMps();
    const float speedB = worldB->preSimulationMoveSpeedMps();
    for (int i = 0; i < 10; ++i) {
        CHECK(worldA->translateVehiclePreSimulation({speedA * (1.0f / 60.0f), 0.0f, 0.0f}));
    }
    for (int i = 0; i < 20; ++i) {
        CHECK(worldB->translateVehiclePreSimulation({speedB * (1.0f / 120.0f), 0.0f, 0.0f}));
    }
    CHECK(std::abs(worldA->chassisPosition()[0] - worldB->chassisPosition()[0]) < 1e-5f);
}

void testRollingResistanceAndSlopeBehavior() {
    std::string error;

    // Build a 65x65 terrain with a 10-degree ramp for z > -2 m leading onto flat ground (y = 0 for z <= -2 m)
    auto makeRampToFlatTerrain = []() {
        TerrainConfig cfg{};
        cfg.sample_count_x = 65;
        cfg.sample_count_z = 65;
        cfg.cell_size = 1.0f;
        cfg.origin_x = -32.0f;
        cfg.origin_z = -48.0f;
        TerrainData td{};
        td.config = cfg;
        td.heights.resize(static_cast<std::size_t>(cfg.sample_count_x) * cfg.sample_count_z, 0.0f);
        const float slope = std::tan(10.0f * (3.14159265358979323846f / 180.0f));
        for (std::uint32_t iz = 0; iz < cfg.sample_count_z; ++iz) {
            const float z = cfg.origin_z + static_cast<float>(iz) * cfg.cell_size;
            const float h = (z > -2.0f) ? (z + 2.0f) * slope : 0.0f;
            for (std::uint32_t ix = 0; ix < cfg.sample_count_x; ++ix) {
                td.heights[static_cast<std::size_t>(iz) * cfg.sample_count_x + ix] = h;
            }
        }
        return td;
    };

    const auto rampTerrain = makeRampToFlatTerrain();
    auto worldRR = PhysicsWorld::create(PhysicsConfig{}, error);
    auto worldNoRR = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(worldRR.has_value() && worldNoRR.has_value());
    CHECK(worldRR->createTerrainCollider(rampTerrain, error));
    CHECK(worldNoRR->createTerrainCollider(rampTerrain, error));

    VehicleSuspensionConfig cfgRR{};
    cfgRR.chassis.initial_position = {0.0f, 1.5f, 4.0f};
    VehicleSuspensionConfig cfgNoRR = cfgRR;
    cfgNoRR.rolling_resistance_coeff = 0.0f;

    CHECK(worldRR->createSuspendedVehicle(cfgRR, error));
    CHECK(worldNoRR->createSuspendedVehicle(cfgNoRR, error));
    worldRR->setPaused(false);
    worldNoRR->setPaused(false);

    // 1 & 2. Roll down ramp onto flat ground, then coast for 3.0s
    for (int i = 0; i < 150; ++i) {
        CHECK(worldRR->stepFrame(1.0f / 60.0f).step_succeeded);
        CHECK(worldNoRR->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const float speedAfterRampRR = worldRR->vehicleTelemetry().chassis_speed_mps;
    CHECK(speedAfterRampRR > 0.5f);

    for (int i = 0; i < 180; ++i) {
        CHECK(worldRR->stepFrame(1.0f / 60.0f).step_succeeded);
        CHECK(worldNoRR->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto telEndRR = worldRR->vehicleTelemetry();
    const auto telEndNoRR = worldNoRR->vehicleTelemetry();
    // Rolling resistance dissipates significantly more energy than zero-C_rr baseline
    CHECK(telEndRR.chassis_speed_mps < speedAfterRampRR - 0.5f);
    CHECK(telEndRR.chassis_speed_mps < telEndNoRR.chassis_speed_mps - 0.5f);
    for (const auto& w : telEndRR.wheels) {
        CHECK(w.has_contact);
        CHECK(std::isfinite(w.angular_velocity_rad_s));
    }

    // 3. Gentle 6-degree slope: still rolls downhill, but slower than without rolling resistance
    TerrainConfig slopeCfg{};
    slopeCfg.sample_count_x = 65;
    slopeCfg.sample_count_z = 65;
    slopeCfg.cell_size = 1.0f;
    slopeCfg.origin_x = -32.0f;
    slopeCfg.origin_z = -32.0f;
    TerrainData slopeTerrain{};
    slopeTerrain.config = slopeCfg;
    slopeTerrain.heights.resize(static_cast<std::size_t>(slopeCfg.sample_count_x) * slopeCfg.sample_count_z, 0.0f);
    const float slope6 = std::tan(6.0f * (3.14159265358979323846f / 180.0f));
    for (std::uint32_t iz = 0; iz < slopeCfg.sample_count_z; ++iz) {
        const float z = slopeCfg.origin_z + static_cast<float>(iz) * slopeCfg.cell_size;
        const float h = z * slope6;
        for (std::uint32_t ix = 0; ix < slopeCfg.sample_count_x; ++ix) {
            slopeTerrain.heights[static_cast<std::size_t>(iz) * slopeCfg.sample_count_x + ix] = h;
        }
    }

    auto slopeWorldRR = PhysicsWorld::create(PhysicsConfig{}, error);
    auto slopeWorldNoRR = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(slopeWorldRR->createTerrainCollider(slopeTerrain, error));
    CHECK(slopeWorldNoRR->createTerrainCollider(slopeTerrain, error));
    VehicleSuspensionConfig slopeVehRR{};
    slopeVehRR.chassis.initial_position = {0.0f, 0.5f, 0.0f};
    VehicleSuspensionConfig slopeVehNoRR = slopeVehRR;
    slopeVehNoRR.rolling_resistance_coeff = 0.0f;
    CHECK(slopeWorldRR->createSuspendedVehicle(slopeVehRR, error));
    CHECK(slopeWorldNoRR->createSuspendedVehicle(slopeVehNoRR, error));
    slopeWorldRR->setPaused(false);
    slopeWorldNoRR->setPaused(false);

    for (int i = 0; i < 120; ++i) {
        CHECK(slopeWorldRR->stepFrame(1.0f / 60.0f).step_succeeded);
        CHECK(slopeWorldNoRR->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const float slopeSpeedRR = slopeWorldRR->vehicleTelemetry().chassis_speed_mps;
    const float slopeSpeedNoRR = slopeWorldNoRR->vehicleTelemetry().chassis_speed_mps;
    CHECK(slopeSpeedRR > 0.2f);
    CHECK(slopeSpeedRR < slopeSpeedNoRR);

    // 4 & 5. Stationary stability at zero speed on flat terrain (no unwanted movement/jitter)
    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 33;
    flatCfg.sample_count_z = 33;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -16.0f;
    flatCfg.origin_z = -16.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(33u * 33u, 0.0f);

    auto flatWorld = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(flatWorld->createTerrainCollider(flatTerrain, error));
    VehicleSuspensionConfig flatVeh{};
    flatVeh.chassis.initial_position = {0.0f, 0.2f, 0.0f};
    CHECK(flatWorld->createSuspendedVehicle(flatVeh, error));
    flatWorld->setPaused(false);
    for (int i = 0; i < 180; ++i) {
        CHECK(flatWorld->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto restPos = flatWorld->chassisPosition();
    const auto restTel = flatWorld->vehicleTelemetry();
    CHECK(restTel.chassis_speed_mps < 0.02f);
    CHECK(std::abs(restPos[0]) < 0.02f && std::abs(restPos[2]) < 0.02f);

    // 6. Stability across different frame rates (60 Hz vs 120 Hz)
    auto world60 = PhysicsWorld::create(PhysicsConfig{}, error);
    auto world120 = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world60->createTerrainCollider(rampTerrain, error));
    CHECK(world120->createTerrainCollider(rampTerrain, error));
    CHECK(world60->createSuspendedVehicle(cfgRR, error));
    CHECK(world120->createSuspendedVehicle(cfgRR, error));
    world60->setPaused(false);
    world120->setPaused(false);
    for (int i = 0; i < 60; ++i) {
        CHECK(world60->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    for (int i = 0; i < 120; ++i) {
        CHECK(world120->stepFrame(1.0f / 120.0f).step_succeeded);
    }
    CHECK(std::abs(world60->vehicleTelemetry().chassis_speed_mps -
                   world120->vehicleTelemetry().chassis_speed_mps) < 0.05f);
}

void testAttitudeAndTerrainSlopeTelemetry() {
    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    const std::array<float, 3> fwdMinusZ{0.0f, 0.0f, -1.0f};

    auto makeAllContact = [](const std::array<float, 3>& normal) {
        std::array<WheelTelemetry, 4> wheels{};
        for (auto& w : wheels) {
            w.has_contact = true;
            w.contact_normal_world = normal;
        }
        return wheels;
    };

    // 1. Uphill ahead (-Z rising 10 deg => normal tilted toward +Z) -> longitudinal = +10 deg
    {
        const float r = 10.0f * kDegToRad;
        const auto wheels = makeAllContact({0.0f, std::cos(r), std::sin(r)});
        const auto s = computeTerrainSlopeFromContacts(wheels, fwdMinusZ);
        CHECK(s.longitudinal_valid && s.lateral_valid);
        CHECK(std::abs(s.longitudinal_deg - 10.0f) < 1e-3f);
        CHECK(std::abs(s.lateral_deg) < 1e-3f);
    }

    // 2. Downhill ahead (-Z dropping 10 deg => normal tilted toward -Z) -> longitudinal = -10 deg
    {
        const float r = 10.0f * kDegToRad;
        const auto wheels = makeAllContact({0.0f, std::cos(r), -std::sin(r)});
        const auto s = computeTerrainSlopeFromContacts(wheels, fwdMinusZ);
        CHECK(s.longitudinal_valid && s.lateral_valid);
        CHECK(std::abs(s.longitudinal_deg - (-10.0f)) < 1e-3f);
    }

    // 3. Right-side-down (+X dropping 8 deg => normal tilted toward +X) -> lateral = +8 deg
    {
        const float r = 8.0f * kDegToRad;
        const auto wheels = makeAllContact({std::sin(r), std::cos(r), 0.0f});
        const auto s = computeTerrainSlopeFromContacts(wheels, fwdMinusZ);
        CHECK(s.longitudinal_valid && s.lateral_valid);
        CHECK(std::abs(s.lateral_deg - 8.0f) < 1e-3f);
        CHECK(std::abs(s.longitudinal_deg) < 1e-3f);
    }

    // 4. Left-side-down (+X rising 8 deg => normal tilted toward -X) -> lateral = -8 deg
    {
        const float r = 8.0f * kDegToRad;
        const auto wheels = makeAllContact({-std::sin(r), std::cos(r), 0.0f});
        const auto s = computeTerrainSlopeFromContacts(wheels, fwdMinusZ);
        CHECK(s.longitudinal_valid && s.lateral_valid);
        CHECK(std::abs(s.lateral_deg - (-8.0f)) < 1e-3f);
    }

    // 5. Heading rotation: facing +X on a slope dropping toward +X -> longitudinal = -8 deg
    {
        const float r = 8.0f * kDegToRad;
        const auto wheels = makeAllContact({std::sin(r), std::cos(r), 0.0f});
        const auto s = computeTerrainSlopeFromContacts(wheels, {1.0f, 0.0f, 0.0f});
        CHECK(s.longitudinal_valid && s.lateral_valid);
        CHECK(std::abs(s.longitudinal_deg - (-8.0f)) < 1e-3f);
        CHECK(std::abs(s.lateral_deg) < 1e-3f);
    }

    // 6. Contact-count handling
    {
        std::array<WheelTelemetry, 4> noContacts{};
        const auto s0 = computeTerrainSlopeFromContacts(noContacts, fwdMinusZ);
        CHECK(!s0.longitudinal_valid && !s0.lateral_valid);

        std::array<WheelTelemetry, 4> frontOnly{};
        frontOnly[0].has_contact = true;
        frontOnly[1].has_contact = true;
        const auto sFront = computeTerrainSlopeFromContacts(frontOnly, fwdMinusZ);
        CHECK(!sFront.longitudinal_valid && sFront.lateral_valid);

        std::array<WheelTelemetry, 4> leftOnly{};
        leftOnly[0].has_contact = true;
        leftOnly[2].has_contact = true;
        const auto sLeft = computeTerrainSlopeFromContacts(leftOnly, fwdMinusZ);
        CHECK(sLeft.longitudinal_valid && !sLeft.lateral_valid);

        std::array<WheelTelemetry, 4> threeWheels{};
        threeWheels[0].has_contact = true;
        threeWheels[1].has_contact = true;
        threeWheels[2].has_contact = true;
        const auto s3 = computeTerrainSlopeFromContacts(threeWheels, fwdMinusZ);
        CHECK(s3.longitudinal_valid && s3.lateral_valid);
    }

    // 7. End-to-end PhysicsWorld check: airborne -> N/A, settled on 6-deg downhill -> ~ -6 deg
    std::string error;
    TerrainConfig slopeCfg{};
    slopeCfg.sample_count_x = 65;
    slopeCfg.sample_count_z = 65;
    slopeCfg.cell_size = 1.0f;
    slopeCfg.origin_x = -32.0f;
    slopeCfg.origin_z = -32.0f;
    TerrainData slopeTerrain{};
    slopeTerrain.config = slopeCfg;
    slopeTerrain.heights.resize(static_cast<std::size_t>(slopeCfg.sample_count_x) * slopeCfg.sample_count_z, 0.0f);
    const float slope6 = std::tan(6.0f * kDegToRad);
    for (std::uint32_t iz = 0; iz < slopeCfg.sample_count_z; ++iz) {
        const float z = slopeCfg.origin_z + static_cast<float>(iz) * slopeCfg.cell_size;
        const float h = z * slope6;
        for (std::uint32_t ix = 0; ix < slopeCfg.sample_count_x; ++ix) {
            slopeTerrain.heights[static_cast<std::size_t>(iz) * slopeCfg.sample_count_x + ix] = h;
        }
    }

    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    CHECK(world->createTerrainCollider(slopeTerrain, error));
    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 1.5f, 0.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));

    const auto airTel = world->vehicleTelemetry();
    CHECK(!airTel.terrain_slope.longitudinal_valid);
    CHECK(!airTel.terrain_slope.lateral_valid);

    world->setPaused(false);
    for (int i = 0; i < 90; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto slopeTel = world->vehicleTelemetry();
    CHECK(slopeTel.terrain_slope.longitudinal_valid);
    CHECK(slopeTel.terrain_slope.lateral_valid);
    CHECK(std::abs(slopeTel.terrain_slope.longitudinal_deg - (-6.0f)) < 1.0f);
    CHECK(std::abs(slopeTel.terrain_slope.lateral_deg) < 1.0f);
    CHECK(slopeTel.chassis_pitch_deg < -4.0f);
}

void testYawRotationAndFullSceneReset() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 33;
    flatCfg.sample_count_z = 33;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -16.0f;
    flatCfg.origin_z = -16.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(33u * 33u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {2.0f, 1.5f, -3.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));
    CHECK(std::abs(world->preSimulationYawSpeedDegPerSec() - 90.0f) < 1e-6f);

    const auto spawnPos = world->chassisPosition();
    const auto spawnMat = world->chassisWorldMatrix();
    std::array<std::array<float, 16>, 4> spawnWheels{};
    for (std::size_t i = 0; i < 4; ++i) {
        spawnWheels[i] = world->wheelWorldMatrix(i);
    }

    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    // 1. NUM1 (+yaw) rotates left around +Y: chassis -Z forward (-col2) turns toward -X
    CHECK(world->rotateVehicleYawPreSimulation(90.0f * kDegToRad));
    const auto leftPos = world->chassisPosition();
    CHECK(std::abs(leftPos[0] - spawnPos[0]) < 1e-5f);
    CHECK(std::abs(leftPos[1] - spawnPos[1]) < 1e-5f);
    CHECK(std::abs(leftPos[2] - spawnPos[2]) < 1e-5f);
    const auto leftMat = world->chassisWorldMatrix();
    CHECK(-leftMat[8] < -0.99f);
    CHECK(std::abs(-leftMat[10]) < 1e-4f);

    // Wheel world matrices must follow chassis yaw rotation
    const auto flLeftMat = world->wheelWorldMatrix(0);
    CHECK(flLeftMat[12] < spawnPos[0] - 1.0f);

    // NUM3 (-yaw) rotates right around +Y by 180 deg -> faces +X
    CHECK(world->rotateVehicleYawPreSimulation(-180.0f * kDegToRad));
    const auto rightMat = world->chassisWorldMatrix();
    CHECK(-rightMat[8] > 0.99f);

    // 2. Start simulation: rotation is locked, steering + falling mutates state
    world->setPaused(false);
    CHECK(!world->rotateVehicleYawPreSimulation(45.0f * kDegToRad));
    world->setSteeringTarget(-1.0f);
    for (int i = 0; i < 45; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    CHECK(std::abs(world->steeringInput()) > 0.5f);
    CHECK(world->chassisPosition()[1] < spawnPos[1] - 0.1f);

    // 3. Full scene reset while RUNNING restores exact startup state
    CHECK(world->resetScene(error));
    CHECK(world->isPaused());
    CHECK(!world->hasStartedSimulation());
    CHECK(world->isPlacementModeActive());
    CHECK(std::abs(world->steeringInput()) < 1e-6f);
    CHECK(std::abs(world->accumulatorSeconds()) < 1e-6f);

    const auto resetPos = world->chassisPosition();
    const auto resetVel = world->chassisLinearVelocity();
    const auto resetMat = world->chassisWorldMatrix();
    CHECK(std::abs(resetPos[0] - spawnPos[0]) < 1e-5f);
    CHECK(std::abs(resetPos[1] - spawnPos[1]) < 1e-5f);
    CHECK(std::abs(resetPos[2] - spawnPos[2]) < 1e-5f);
    CHECK(std::abs(resetVel[0]) < 1e-6f && std::abs(resetVel[1]) < 1e-6f && std::abs(resetVel[2]) < 1e-6f);
    for (std::size_t k = 0; k < 16; ++k) {
        CHECK(std::abs(resetMat[k] - spawnMat[k]) < 1e-5f);
    }
    for (std::size_t i = 0; i < 4; ++i) {
        const auto wMat = world->wheelWorldMatrix(i);
        for (std::size_t k = 0; k < 16; ++k) {
            CHECK(std::abs(wMat[k] - spawnWheels[i][k]) < 1e-4f);
        }
    }
    const auto resetTel = world->vehicleTelemetry();
    CHECK(resetTel.valid);
    for (const auto& w : resetTel.wheels) {
        CHECK(std::abs(w.steer_angle_deg) < 1e-4f);
        CHECK(std::abs(w.angular_velocity_rad_s) < 1e-5f);
    }

    // 4. Placement & yaw work again after reset, and reset also works while PAUSED and repeated
    CHECK(world->translateVehiclePreSimulation({1.0f, 0.5f, 1.0f}));
    CHECK(world->rotateVehicleYawPreSimulation(30.0f * kDegToRad));
    CHECK(world->resetScene(error)); // reset from paused
    world->setPaused(false);
    CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    for (int rep = 0; rep < 4; ++rep) {
        CHECK(world->resetScene(error));
        CHECK(world->isPaused());
        CHECK(world->isPlacementModeActive());
        CHECK(world->wheelCount() == 4);
    }
    CHECK(std::abs(world->chassisPosition()[0] - spawnPos[0]) < 1e-5f);
    CHECK(std::abs(world->chassisPosition()[1] - spawnPos[1]) < 1e-5f);
    CHECK(std::abs(world->chassisPosition()[2] - spawnPos[2]) < 1e-5f);
}

void testDrivingControlsAndTransmission() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 129;
    flatCfg.sample_count_z = 129;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -64.0f;
    flatCfg.origin_z = -64.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(129u * 129u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 0.4f, 0.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));

    // 8. No vehicle movement while paused even with drive input
    world->setDriveTarget(1.0f);
    for (int i = 0; i < 30; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    CHECK(std::abs(world->chassisPosition()[2]) < 1e-5f);
    CHECK(std::abs(world->throttleInput()) < 1e-6f);

    // 1. Forward acceleration on W (+1)
    world->setPaused(false);
    for (int i = 0; i < 120; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto fwdTel = world->vehicleTelemetry();
    const auto fwdPos = world->chassisPosition();
    CHECK(fwdTel.throttle_input > 0.9f);
    CHECK(fwdTel.brake_input < 1e-4f);
    CHECK(fwdTel.current_gear >= 1);
    CHECK(fwdTel.engine_rpm > 900.0f);
    CHECK(fwdTel.chassis_speed_mps > 2.0f);
    CHECK(fwdPos[2] < -1.0f); // moved forward (-Z)

    // 6. Speed-sensitive steering reduces max angle at higher speed
    world->setSteeringTarget(-0.6f);
    for (int i = 0; i < 45; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto fastSteerTel = world->vehicleTelemetry();
    CHECK(fastSteerTel.chassis_speed_mps > 3.5f);
    CHECK(fastSteerTel.wheels[0].steer_angle_deg > 3.0f);
    CHECK(fastSteerTel.wheels[0].steer_angle_deg < 17.5f);
    // 7. Simultaneous throttle + steering curves the vehicle (-X)
    CHECK(world->chassisPosition()[0] < -0.2f);
    world->setSteeringTarget(0.0f);

    // 2. Throttle release -> natural deceleration
    world->setDriveTarget(0.0f);
    for (int i = 0; i < 90; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto coastTel = world->vehicleTelemetry();
    CHECK(coastTel.throttle_input < 1e-3f);
    CHECK(coastTel.chassis_speed_mps < fastSteerTel.chassis_speed_mps);
    CHECK(coastTel.chassis_speed_mps > 1.5f);
    CHECK(!coastTel.brake_lights_on);
    CHECK(!coastTel.reverse_lights_on);

    // 3. Pressing S while moving forward brakes first instead of abruptly engaging reverse
    world->setDriveTarget(-1.0f);
    for (int i = 0; i < 5; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto brakeTel = world->vehicleTelemetry();
    CHECK(brakeTel.brake_input > 0.3f);
    CHECK(brakeTel.throttle_input < 0.05f);
    CHECK(brakeTel.current_gear >= 0);
    CHECK(brakeTel.brake_lights_on);
    CHECK(!brakeTel.reverse_lights_on);

    // 4. Holding S after slowing down engages reverse (-1) and moves backward
    for (int i = 0; i < 180; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto revTel = world->vehicleTelemetry();
    CHECK(revTel.current_gear == -1);
    CHECK(revTel.throttle_input > 0.4f);
    CHECK(revTel.chassis_speed_mps > 0.5f);
    CHECK(revTel.reverse_lights_on);
    CHECK(!revTel.brake_lights_on);
    const auto revVel = world->chassisLinearVelocity();
    CHECK(revVel[2] > 0.3f || revVel[0] > 0.3f); // moving backward relative to vehicle

    // 5. Pressing W while moving backward brakes first before engaging forward gear
    world->setDriveTarget(1.0f);
    for (int i = 0; i < 5; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto revBrakeTel = world->vehicleTelemetry();
    CHECK(revBrakeTel.brake_input > 0.3f);

    // 9. Reset restores throttle, brake, steering, and transmission gear to neutral
    CHECK(world->resetScene(error));
    const auto resetTel = world->vehicleTelemetry();
    CHECK(world->isPaused());
    CHECK(std::abs(resetTel.throttle_input) < 1e-6f);
    CHECK(std::abs(resetTel.brake_input) < 1e-6f);
    CHECK(std::abs(resetTel.steering_input) < 1e-6f);
    CHECK(resetTel.current_gear == 0);
    CHECK(resetTel.chassis_speed_mps < 1e-5f);

    // Repeated pause/resume and reset cycles remain stable
    for (int cycle = 0; cycle < 3; ++cycle) {
        world->setPaused(false);
        world->setDriveTarget(1.0f);
        for (int i = 0; i < 15; ++i) {
            CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
        }
        world->setPaused(true);
        CHECK(world->resetScene(error));
        CHECK(world->vehicleTelemetry().current_gear == 0);
    }
}

void testCenterOfMassAndRolloverTelemetry() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 65;
    flatCfg.sample_count_z = 65;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -32.0f;
    flatCfg.origin_z = -32.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(65u * 65u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {1.0f, 0.5f, -2.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));

    // 1. Collision geometry bounds unchanged in world space despite lowered COM
    const auto bounds = world->chassisWorldBoundsMinMax();
    CHECK(std::abs(bounds[0] - (1.0f - 0.935f)) < 1e-4f);
    CHECK(std::abs(bounds[1] - (0.5f + 0.300f)) < 1e-4f);
    CHECK(std::abs(bounds[2] - (-2.0f - 2.020f)) < 1e-4f);
    CHECK(std::abs(bounds[3] - (1.0f + 0.935f)) < 1e-4f);
    CHECK(std::abs(bounds[4] - (0.5f + 2.000f)) < 1e-4f);
    CHECK(std::abs(bounds[5] - (-2.0f + 2.020f)) < 1e-4f);

    // 2 & 3. COM at intended local offset +0.750 m, total mass 1900 kg, parallel-axis inertia
    const auto localCom = world->chassisCenterOfMassLocal();
    const auto worldCom = world->chassisCenterOfMassWorld();
    CHECK(std::abs(localCom[0]) < 1e-5f);
    CHECK(std::abs(localCom[1] - 0.750f) < 1e-5f);
    CHECK(std::abs(localCom[2]) < 1e-5f);
    CHECK(std::abs(worldCom[0] - 1.0f) < 1e-5f);
    CHECK(std::abs(worldCom[1] - (0.5f + 0.750f)) < 1e-5f);
    CHECK(std::abs(worldCom[2] - (-2.0f)) < 1e-5f);
    CHECK(std::abs(world->chassisMassKg() - 1900.0f) < 1e-3f);

    const auto inertia = world->chassisPrincipalInertia();
    CHECK(std::abs(inertia[0] - 3345.84f) < 1.0f);
    CHECK(std::abs(inertia[1] - 3137.93f) < 1.0f);
    CHECK(std::abs(inertia[2] - 1315.32f) < 1.0f);

    // 7. Initial telemetry finite and zeroed (no spike)
    const auto initTel = world->vehicleTelemetry();
    CHECK(std::isfinite(initTel.roll_angular_velocity_deg_s));
    CHECK(std::isfinite(initTel.lateral_acceleration_mps2));
    CHECK(std::isfinite(initTel.lateral_acceleration_g));
    CHECK(std::abs(initTel.roll_angular_velocity_deg_s) < 1e-5f);
    CHECK(std::abs(initTel.lateral_acceleration_mps2) < 1e-5f);
    CHECK(!initTel.com_height_valid);

    // 4 & 5. Settle on flat ground: stable at rest, COM height ~0.75 m, suspension & wheels valid
    world->setPaused(false);
    for (int i = 0; i < 120; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto restTel = world->vehicleTelemetry();
    CHECK(restTel.com_height_valid);
    CHECK(restTel.com_height_above_ground_m > 0.65f && restTel.com_height_above_ground_m < 0.85f);
    CHECK(restTel.chassis_speed_mps < 0.05f);
    CHECK(std::abs(restTel.roll_angular_velocity_deg_s) < 1.0f);
    CHECK(std::abs(restTel.lateral_acceleration_mps2) < 0.1f);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(restTel.wheels[i].has_contact);
        CHECK(std::isfinite(world->wheelWorldMatrix(i)[13]));
    }

    // Drive forward + steer to verify finite lateral accel & roll rate without spike
    world->setDriveTarget(1.0f);
    world->setSteeringTarget(-0.8f);
    for (int i = 0; i < 60; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto turnTel = world->vehicleTelemetry();
    CHECK(std::isfinite(turnTel.lateral_acceleration_mps2));
    CHECK(std::isfinite(turnTel.lateral_acceleration_g));
    CHECK(std::isfinite(turnTel.roll_angular_velocity_deg_s));
    CHECK(std::abs(turnTel.lateral_acceleration_mps2) > 0.2f);

    // 6. Reset restores COM and zeroed acceleration/angular-velocity telemetry without spikes
    CHECK(world->resetScene(error));
    const auto resetTel = world->vehicleTelemetry();
    const auto resetWorldCom = world->chassisCenterOfMassWorld();
    CHECK(std::abs(resetWorldCom[1] - (0.5f + 0.750f)) < 1e-5f);
    CHECK(std::abs(resetTel.lateral_acceleration_mps2) < 1e-5f);
    CHECK(std::abs(resetTel.roll_angular_velocity_deg_s) < 1e-5f);
    CHECK(!resetTel.com_height_valid);

    world->setPaused(false);
    CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    const auto firstStepTel = world->vehicleTelemetry();
    CHECK(std::abs(firstStepTel.lateral_acceleration_mps2) < 0.5f);
}

void testHandbrakeBehavior() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 129;
    flatCfg.sample_count_z = 129;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -64.0f;
    flatCfg.origin_z = -64.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(129u * 129u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    CHECK(vehCfg.wheels[0].max_hand_brake_torque_nm == 0.0f);
    CHECK(vehCfg.wheels[1].max_hand_brake_torque_nm == 0.0f);
    CHECK(vehCfg.wheels[2].max_hand_brake_torque_nm > 0.0f);
    CHECK(vehCfg.wheels[3].max_hand_brake_torque_nm > 0.0f);
    vehCfg.chassis.initial_position = {0.0f, 0.4f, 0.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));

    // Handbrake toggle does not activate while paused
    world->toggleHandBrake();
    for (int i = 0; i < 15; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    CHECK(std::abs(world->handBrakeInput()) < 1e-6f);

    // Accelerate forward, then release throttle and toggle handbrake ON
    world->setPaused(false);
    world->setDriveTarget(1.0f);
    for (int i = 0; i < 90; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const float speedBeforeHB = world->vehicleTelemetry().chassis_speed_mps;
    CHECK(speedBeforeHB > 1.5f);

    world->setDriveTarget(0.0f);
    world->toggleHandBrake();
    CHECK(std::abs(world->handBrakeInput() - 1.0f) < 1e-6f);
    for (int i = 0; i < 30; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto hbTel = world->vehicleTelemetry();
    CHECK(std::abs(hbTel.hand_brake_input - 1.0f) < 1e-5f);
    CHECK(hbTel.chassis_speed_mps < speedBeforeHB - 0.5f);
    // Rear wheels are slowed/locked by handbrake while front wheels stay free of handbrake torque
    CHECK(std::abs(hbTel.wheels[2].angular_velocity_rad_s) <
          std::abs(hbTel.wheels[0].angular_velocity_rad_s));
    CHECK(std::abs(hbTel.wheels[3].angular_velocity_rad_s) <
          std::abs(hbTel.wheels[1].angular_velocity_rad_s));

    // Second toggle releases handbrake
    world->toggleHandBrake();
    CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    CHECK(std::abs(world->handBrakeInput()) < 1e-5f);

    world->setDriveTarget(1.0f);
    world->setSteeringTarget(-0.6f);
    world->toggleHandBrake();
    for (int i = 0; i < 30; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto comboTel = world->vehicleTelemetry();
    CHECK(std::isfinite(comboTel.chassis_speed_mps));
    CHECK(std::isfinite(comboTel.wheels[0].steer_angle_deg));

    // Reset clears handbrake state
    CHECK(world->resetScene(error));
    CHECK(std::abs(world->handBrakeInput()) < 1e-6f);
    CHECK(std::abs(world->vehicleTelemetry().hand_brake_input) < 1e-6f);
}

void testFixedStepRenderInterpolation() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 129;
    flatCfg.sample_count_z = 129;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -64.0f;
    flatCfg.origin_z = -64.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(129u * 129u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 0.4f, 0.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));

    // Placement syncs prev & curr render poses (no stale streak)
    CHECK(world->translateVehiclePreSimulation({2.0f, 0.0f, -1.0f}));
    CHECK(std::abs(world->interpolatedChassisPosition()[0] - 2.0f) < 1e-5f);
    CHECK(std::abs(world->interpolatedChassisPosition()[2] - (-1.0f)) < 1e-5f);

    // Start simulation and build forward speed
    world->setPaused(false);
    world->setDriveTarget(1.0f);
    const float fixedDt = world->config().fixed_timestep_seconds;
    for (int i = 0; i < 60; ++i) {
        CHECK(world->stepFrame(fixedDt).step_succeeded);
    }

    // Half-step accumulator produces alpha ~ 0.5 and interpolated pose between prev and curr
    const auto posBeforeHalf = world->chassisPosition();
    const auto wheelBeforeHalf = world->wheelWorldMatrix(0);
    const auto halfRes = world->stepFrame(2.5f * fixedDt);
    CHECK(halfRes.step_succeeded);
    CHECK(halfRes.substeps_executed == 2);
    CHECK(std::abs(world->interpolationAlpha() - 0.5f) < 1e-3f);

    const auto posAfterTwo = world->chassisPosition();
    const auto interpPos = world->interpolatedChassisPosition();
    const auto interpMat = world->interpolatedChassisWorldMatrix();
    const auto interpWheel = world->interpolatedWheelWorldMatrix(0);
    const auto wheelAfterTwo = world->wheelWorldMatrix(0);

    CHECK(interpPos[2] < posBeforeHalf[2] && interpPos[2] > posAfterTwo[2]);
    CHECK(std::abs(interpMat[14] - interpPos[2]) < 1e-5f);
    CHECK(interpWheel[14] < wheelBeforeHalf[14] && interpWheel[14] > wheelAfterTwo[14]);

    // Pause and reset synchronize render poses with zero jump
    world->setPaused(true);
    CHECK(std::abs(world->interpolationAlpha() - 1.0f) < 1e-6f);
    CHECK(std::abs(world->interpolatedChassisPosition()[2] - posAfterTwo[2]) < 1e-5f);

    CHECK(world->resetScene(error));
    CHECK(std::abs(world->interpolatedChassisPosition()[0] - 0.0f) < 1e-5f);
    CHECK(std::abs(world->interpolatedChassisPosition()[2] - 0.0f) < 1e-5f);
}

void testHighSpeedStepSteeringAndRolloverResistance() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 257;
    flatCfg.sample_count_z = 257;
    flatCfg.cell_size = 2.0f;
    flatCfg.origin_x = -256.0f;
    flatCfg.origin_z = -256.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(257u * 257u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 0.2f, 180.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));
    world->setPaused(false);

    // 1. Verify full low-speed steering authority is preserved at rest / <= 2 m/s
    world->setSteeringTarget(-1.0f);
    for (int i = 0; i < 60; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto lowSpeedTel = world->vehicleTelemetry();
    CHECK(lowSpeedTel.wheels[0].steer_angle_deg > 28.5f);
    CHECK(lowSpeedTel.wheels[1].steer_angle_deg > 28.5f);

    // Return steering to neutral and accelerate straight to >= 12 m/s
    world->setSteeringTarget(0.0f);
    for (int i = 0; i < 60; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    world->setDriveTarget(1.0f);
    bool reachedHighSpeed = false;
    for (int i = 0; i < 600; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
        if (world->vehicleTelemetry().chassis_speed_mps >= 12.5f) {
            reachedHighSpeed = true;
            break;
        }
    }
    CHECK(reachedHighSpeed);

    const auto velBefore = world->chassisLinearVelocity();
    const float speedBefore = std::sqrt(
        velBefore[0] * velBefore[0] + velBefore[1] * velBefore[1] + velBefore[2] * velBefore[2]);
    CHECK(speedBefore >= 12.0f);
    const std::array<float, 3> dirBefore{
        velBefore[0] / speedBefore, velBefore[1] / speedBefore, velBefore[2] / speedBefore
    };

    // 2. Apply abrupt full steering while maintaining throttle
    world->setSteeringTarget(1.0f);

    // Initially (~0.33 s), translational velocity retains its original direction
    for (int i = 0; i < 20; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto velEarly = world->chassisLinearVelocity();
    const float speedEarly = std::sqrt(
        velEarly[0] * velEarly[0] + velEarly[1] * velEarly[1] + velEarly[2] * velEarly[2]);
    CHECK(speedEarly > 10.0f);
    const float earlyAlign =
        (velEarly[0] * dirBefore[0] + velEarly[1] * dirBefore[1] + velEarly[2] * dirBefore[2]) /
        speedEarly;
    CHECK(earlyAlign > 0.85f);

    // Continue cornering for 2.0 s and monitor slip, roll, lateral G, and upright stability
    float maxLateralSlipDeg = 0.0f;
    float maxAbsRollDeg = 0.0f;
    float maxAbsLatG = 0.0f;
    for (int i = 0; i < 120; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
        const auto tel = world->vehicleTelemetry();
        for (const auto& w : tel.wheels) {
            maxLateralSlipDeg = std::max(maxLateralSlipDeg, std::abs(w.lateral_slip_deg));
        }
        maxAbsRollDeg = std::max(maxAbsRollDeg, std::abs(tel.chassis_roll_deg));
        maxAbsLatG = std::max(maxAbsLatG, std::abs(tel.lateral_acceleration_g));
    }

    CHECK(maxLateralSlipDeg > 5.0f);
    CHECK(maxAbsRollDeg < 30.0f);
    CHECK(maxAbsLatG < 0.90f);
    CHECK(world->chassisCenterOfMassWorld()[1] > 0.5f);
}

void testProgressiveLateralGripAndSlipTracks() {
    std::string error;
    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    if (!world) {
        return;
    }

    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 257;
    flatCfg.sample_count_z = 257;
    flatCfg.cell_size = 2.0f;
    flatCfg.origin_x = -256.0f;
    flatCfg.origin_z = -256.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.assign(257u * 257u, 0.0f);
    CHECK(world->createTerrainCollider(flatTerrain, error));

    VehicleSuspensionConfig vehCfg{};
    vehCfg.chassis.initial_position = {0.0f, 0.2f, 180.0f};
    CHECK(world->createSuspendedVehicle(vehCfg, error));

    offroad::world::TireTrackSystem trackSystem;
    world->setTireTrackSystem(&trackSystem);
    world->setPaused(false);
    world->setDriveTarget(1.0f);

    bool reachedSpeed = false;
    for (int i = 0; i < 600; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
        if (world->vehicleTelemetry().chassis_speed_mps >= 12.0f) {
            reachedSpeed = true;
            break;
        }
    }
    CHECK(reachedSpeed);
    (void)trackSystem.consumePendingSegments();

    // Induce high slip angle via abrupt steer + brief handbrake pulse, then release handbrake
    world->setSteeringTarget(-1.0f);
    world->setHandBrakeTarget(1.0f);
    float maxSlipDeg = 0.0f;
    float maxLatGAtHighSlip = 0.0f;
    auto sampleSlipAndLatG = [&]() {
        const auto tel = world->vehicleTelemetry();
        float stepMaxSlip = 0.0f;
        for (const auto& w : tel.wheels) {
            stepMaxSlip = std::max(stepMaxSlip, std::abs(w.lateral_slip_deg));
        }
        maxSlipDeg = std::max(maxSlipDeg, stepMaxSlip);
        if (stepMaxSlip > 10.0f) {
            maxLatGAtHighSlip = std::max(maxLatGAtHighSlip, std::abs(tel.lateral_acceleration_g));
        }
    };
    for (int i = 0; i < 30; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
        sampleSlipAndLatG();
    }
    world->setHandBrakeTarget(0.0f);
    for (int i = 0; i < 90; ++i) {
        CHECK(world->stepFrame(1.0f / 60.0f).step_succeeded);
        sampleSlipAndLatG();
    }

    CHECK(maxSlipDeg > 10.0f);
    CHECK(maxLatGAtHighSlip < 0.85f);
    CHECK(std::abs(world->vehicleTelemetry().chassis_roll_deg) < 35.0f);

    const auto slipSegments = trackSystem.consumePendingSegments();
    CHECK(!slipSegments.empty());
    float maxSlipIntensity = 0.0f;
    for (const auto& seg : slipSegments) {
        maxSlipIntensity = std::max(maxSlipIntensity, seg.slip_intensity);
    }
    CHECK(maxSlipIntensity > 0.25f);
}

void testWaterBuoyancyAndReset() {
    std::string error;
    TerrainConfig cfg{};
    cfg.sample_count_x = 65;
    cfg.sample_count_z = 65;
    cfg.cell_size = 1.0f;
    cfg.origin_x = -32.0f;
    cfg.origin_z = -32.0f;
    TerrainData lagoonPool{};
    lagoonPool.config = cfg;
    lagoonPool.heights.resize(static_cast<std::size_t>(cfg.sample_count_x) * cfg.sample_count_z, -1.35f);

    auto worldWet = PhysicsWorld::create(PhysicsConfig{}, error);
    auto worldDry = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(worldWet.has_value() && worldDry.has_value());
    CHECK(worldWet->createTerrainCollider(lagoonPool, error));
    CHECK(worldDry->createTerrainCollider(lagoonPool, error));

    VehicleSuspensionConfig vCfg{};
    vCfg.chassis.initial_position = {0.0f, -1.30f, 10.0f};
    CHECK(worldWet->createSuspendedVehicle(vCfg, error));
    CHECK(worldDry->createSuspendedVehicle(vCfg, error));

    WaterPhysicsConfig wCfg{};
    wCfg.enabled = true;
    wCfg.water_level_y = -0.25f; // 1.10 m depth above -1.35 m bed
    wCfg.world_min_x = -30.0f;
    wCfg.world_min_z = -30.0f;
    wCfg.world_size_x = 60.0f;
    wCfg.world_size_z = 60.0f;
    worldWet->setWaterPhysicsConfig(wCfg);

    // While paused, no water interaction sample is produced
    CHECK(!worldWet->waterInteractionSample().valid);

    worldWet->setPaused(false);
    worldDry->setPaused(false);

    // 1. Settle in 1.10 m deep lagoon: all 4 wheels stay on the bed, chassis does not float
    for (int i = 0; i < 120; ++i) {
        CHECK(worldWet->stepFrame(1.0f / 60.0f).step_succeeded);
        CHECK(worldDry->stepFrame(1.0f / 60.0f).step_succeeded);
    }

    const auto settledSample = worldWet->waterInteractionSample();
    CHECK(settledSample.valid);
    CHECK(settledSample.chassis_submersion > 0.05f);
    CHECK(settledSample.total_buoyancy_force_n > 0.0f);
    CHECK(settledSample.total_buoyancy_force_n < vCfg.chassis.mass_kg * 9.81f);
    for (std::size_t w = 0; w < 4; ++w) {
        CHECK(worldWet->wheelHasContact(w));
    }

    // 2. Drive forward: hydrodynamic drag slows wet vehicle compared to dry baseline
    worldWet->setDriveTarget(1.0f);
    worldDry->setDriveTarget(1.0f);
    for (int i = 0; i < 120; ++i) {
        CHECK(worldWet->stepFrame(1.0f / 60.0f).step_succeeded);
        CHECK(worldDry->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const float wetSpeed = worldWet->vehicleTelemetry().chassis_speed_mps;
    const float drySpeed = worldDry->vehicleTelemetry().chassis_speed_mps;
    CHECK(drySpeed > 1.0f);
    CHECK(wetSpeed < drySpeed - 0.3f);
    for (std::size_t w = 0; w < 4; ++w) {
        CHECK(worldWet->wheelHasContact(w));
    }

    // 3. resetScene() clears water interaction state
    CHECK(worldWet->resetScene(error));
    const auto resetSample = worldWet->waterInteractionSample();
    CHECK(!resetSample.valid);
    CHECK(resetSample.chassis_submersion == 0.0f);
    CHECK(resetSample.total_buoyancy_force_n == 0.0f);

    // 4. Stationary vehicle in water with zero throttle does not spin wheels or generate false waves/foam
    worldWet->setDriveTarget(0.0f);
    for (int i = 0; i < 180; ++i) {
        CHECK(worldWet->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    const auto idleWetTel = worldWet->vehicleTelemetry();
    const auto idleWaterSample = worldWet->waterInteractionSample();
    CHECK(idleWetTel.valid);
    CHECK(idleWetTel.chassis_speed_mps < 0.08f);
    for (std::size_t w = 0; w < 4; ++w) {
        CHECK(std::abs(idleWetTel.wheels[w].angular_velocity_rad_s) < 0.25f);
        CHECK(idleWaterSample.wheels[w].speed_mps < 0.01f);
    }

    // 5. Parked vehicle on both solid terrain and in water settles without periodic vertical bouncing
    CHECK(worldDry->resetScene(error));
    worldDry->setPaused(false);
    worldDry->setDriveTarget(0.0f);
    for (int i = 0; i < 120; ++i) {
        CHECK(worldDry->stepFrame(1.0f / 60.0f).step_succeeded);
    }
    float maxDryVy = 0.0f;
    float maxWetVy = 0.0f;
    for (int i = 0; i < 180; ++i) {
        CHECK(worldDry->stepFrame(1.0f / 60.0f).step_succeeded);
        CHECK(worldWet->stepFrame(1.0f / 60.0f).step_succeeded);
        maxDryVy = std::max(maxDryVy, std::abs(worldDry->vehicleTelemetry().chassis_vertical_velocity_mps));
        maxWetVy = std::max(maxWetVy, std::abs(worldWet->vehicleTelemetry().chassis_vertical_velocity_mps));
    }
    CHECK(maxDryVy < 0.02f);
    CHECK(maxWetVy < 0.02f);
}

void testDrivetrain2H4HAndDiffLocks() {
    std::string error;
    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 65;
    flatCfg.sample_count_z = 65;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -32.0f;
    flatCfg.origin_z = -32.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.resize(static_cast<std::size_t>(flatCfg.sample_count_x) * flatCfg.sample_count_z, 0.0f);

    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    CHECK(world->createTerrainCollider(flatTerrain, error));
    VehicleSuspensionConfig vCfg{};
    vCfg.chassis.initial_position = {0.0f, 0.0f, 4.0f};
    CHECK(world->createSuspendedVehicle(vCfg, error));

    // 1. Default state: 2H RWD (0.0 / 1.0) with open center, front, and rear differentials (FLT_MAX)
    constexpr float kMaxF = std::numeric_limits<float>::max();
    const auto s0 = world->drivetrainState();
    CHECK(!s0.four_wheel_drive);
    CHECK(!s0.diff_locks_enabled);
    CHECK(s0.front_torque_ratio == 0.0f);
    CHECK(s0.rear_torque_ratio == 1.0f);
    CHECK(s0.center_limited_slip_ratio == kMaxF);
    CHECK(s0.front_limited_slip_ratio == kMaxF);
    CHECK(s0.rear_limited_slip_ratio == kMaxF);

    // 2. Toggle 2H -> 4H -> 2H
    world->toggleFourWheelDrive();
    const auto s4H = world->drivetrainState();
    CHECK(s4H.four_wheel_drive);
    CHECK(s4H.front_torque_ratio == 0.5f);
    CHECK(s4H.rear_torque_ratio == 0.5f);
    CHECK(std::abs(s4H.center_limited_slip_ratio - 1.05f) < 1.0e-5f);
    CHECK(s4H.front_limited_slip_ratio == kMaxF);
    CHECK(s4H.rear_limited_slip_ratio == kMaxF);

    world->toggleFourWheelDrive();
    const auto s2HBack = world->drivetrainState();
    CHECK(!s2HBack.four_wheel_drive);
    CHECK(s2HBack.front_torque_ratio == 0.0f);
    CHECK(s2HBack.rear_torque_ratio == 1.0f);
    CHECK(s2HBack.center_limited_slip_ratio == kMaxF);

    // 3. Toggle axle differential locks OPEN -> LOCKED -> OPEN and verify L1 keeps 2H/4H/LOCK state
    world->toggleDiffLocks();
    const auto sLocked = world->drivetrainState();
    CHECK(sLocked.diff_locks_enabled);
    CHECK(std::abs(sLocked.front_limited_slip_ratio - 1.05f) < 1.0e-5f);
    CHECK(std::abs(sLocked.rear_limited_slip_ratio - 1.05f) < 1.0e-5f);

    world->setLowRange(true);
    const auto sLow = world->drivetrainState();
    CHECK(world->isLowRange());
    CHECK(!sLow.four_wheel_drive);
    CHECK(sLow.diff_locks_enabled);
    CHECK(std::abs(sLow.rear_limited_slip_ratio - 1.05f) < 1.0e-5f);
    world->setLowRange(false);

    world->toggleDiffLocks();
    const auto sUnlocked = world->drivetrainState();
    CHECK(!sUnlocked.diff_locks_enabled);
    CHECK(sUnlocked.front_limited_slip_ratio == kMaxF);
    CHECK(sUnlocked.rear_limited_slip_ratio == kMaxF);

    // 4. Single-rear-wheel lifted over a deep trench in 2H: LOCKED diff drives forward while OPEN diff spins away torque
    TerrainData trenchTerrain = flatTerrain;
    for (std::size_t z = 0; z < trenchTerrain.config.sample_count_z; ++z) {
        const float wz = trenchTerrain.config.origin_z + static_cast<float>(z) * trenchTerrain.config.cell_size;
        for (std::size_t x = 0; x < trenchTerrain.config.sample_count_x; ++x) {
            const float wx = trenchTerrain.config.origin_x + static_cast<float>(x) * trenchTerrain.config.cell_size;
            if (wx < -0.25f && wz > 4.2f && wz < 6.4f) {
                trenchTerrain.heights[z * trenchTerrain.config.sample_count_x + x] = -2.5f;
            }
        }
    }
    auto runTrench = [&](bool lockDiffs) -> float {
        auto tw = PhysicsWorld::create(PhysicsConfig{}, error);
        CHECK(tw.has_value());
        CHECK(tw->createTerrainCollider(trenchTerrain, error));
        VehicleSuspensionConfig tvCfg{};
        tvCfg.chassis.initial_position = {0.0f, 0.0f, 4.0f};
        CHECK(tw->createSuspendedVehicle(tvCfg, error));
        tw->setPaused(false);
        for (int i = 0; i < 45; ++i) {
            CHECK(tw->stepFrame(1.0f / 60.0f).step_succeeded);
        }
        tw->setDiffLocks(lockDiffs);
        tw->setDriveTarget(1.0f);
        for (int i = 0; i < 90; ++i) {
            CHECK(tw->stepFrame(1.0f / 60.0f).step_succeeded);
        }
        return 4.0f - tw->chassisPosition()[2];
    };
    const float openAdvance = runTrench(false);
    const float lockedAdvance = runTrench(true);
    CHECK(lockedAdvance > openAdvance + 0.5f);

    // 5. resetScene() restores 2H and OPEN diffs
    world->setFourWheelDrive(true);
    world->setDiffLocks(true);
    CHECK(world->resetScene(error));
    const auto sReset = world->drivetrainState();
    CHECK(!sReset.four_wheel_drive);
    CHECK(!sReset.diff_locks_enabled);
    CHECK(sReset.front_torque_ratio == 0.0f);
    CHECK(sReset.rear_torque_ratio == 1.0f);
    CHECK(sReset.center_limited_slip_ratio == kMaxF);
    CHECK(sReset.front_limited_slip_ratio == kMaxF);
    CHECK(sReset.rear_limited_slip_ratio == kMaxF);
}

void testVehicleDamageBoulderImpactAndReset() {
    std::string error;
    TerrainConfig tCfg{};
    tCfg.sample_count_x = 129;
    tCfg.sample_count_z = 129;
    tCfg.cell_size = 1.0f;
    tCfg.origin_x = -64.0f;
    tCfg.origin_z = -64.0f;
    tCfg.lagoon.enabled = false;
    tCfg.sand_zone.enabled = false;
    const auto terrain = generateTestTerrain(tCfg, error);
    CHECK(terrain.has_value());
    if (!terrain) {
        return;
    }

    PhysicsConfig pCfg{};
    pCfg.start_paused = false;
    auto pw = PhysicsWorld::create(pCfg, error);
    CHECK(pw.has_value());
    if (!pw) {
        return;
    }
    CHECK(pw->createTerrainCollider(*terrain, error));

    const auto boulder = buildProceduralBoulderMesh();
    const float bx = 6.0f;
    const float bz = -15.0f;
    const float by = terrain->sampleHeight(bx, bz) - boulder.bounds.min[1] - 0.28f;
    offroad::assets::AssetColliderPart bCol{};
    bCol.node_name = "StaticBoulder";
    bCol.kind = offroad::assets::ColliderShapeKind::ConvexHull;
    bCol.vertices = boulder.collision_vertices;
    bCol.bounds = boulder.bounds;
    CHECK(pw->createStaticPropCollider({bCol}, {bx, by, bz}, {0.0f, 0.0f, 0.0f, 1.0f}, error, 0.85f, 0.05f));

    VehicleSuspensionConfig vCfg{};
    vCfg.chassis.initial_position = {6.0f, terrain->sampleHeight(6.0f, 18.0f) + 0.85f, 18.0f};
    CHECK(pw->createSuspendedVehicle(vCfg, error));

    // Gentle driving before hitting the boulder must register zero damage
    pw->setDriveTarget(0.25f);
    for (int i = 0; i < 60; ++i) {
        CHECK(pw->stepFixed(1.0f / 60.0f));
    }
    const auto cleanDmg = pw->vehicleDamageState();
    CHECK(cleanDmg.impact_count == 0u);
    CHECK(cleanDmg.zone_front == 0.0f);
    CHECK(!cleanDmg.engine_disabled);

    // Hard high-speed frontal crash straight into the boulder at (6.0, -15.0)
    // Enable water physics simultaneously to guard against nested BodyLockWrite + BodyLockRead
    // deadlock (SIGABRT) when getWheelWorldTransform() runs on bent wheels inside stepFixed().
    WaterPhysicsConfig wCfg{};
    wCfg.enabled = true;
    wCfg.water_level_y = -0.25f;
    wCfg.world_min_x = -50.0f;
    wCfg.world_min_z = -50.0f;
    wCfg.world_size_x = 100.0f;
    wCfg.world_size_z = 100.0f;
    pw->setWaterPhysicsConfig(wCfg);

    pw->setFourWheelDrive(true);
    pw->setDriveTarget(1.0f);
    for (int i = 0; i < 360; ++i) {
        CHECK(pw->stepFixed(1.0f / 60.0f));
    }
    const auto hitDmg = pw->vehicleDamageState();
    CHECK(hitDmg.impact_count > 0u);
    CHECK(hitDmg.zone_front > 0.0f);
    CHECK(hitDmg.maxImpactStrength() > 0.05f);
    CHECK(hitDmg.engine_disabled);
    CHECK(hitDmg.engine_health < 0.5f);
    CHECK(pw->vehicleTelemetry().engine_rpm == 0.0f);
    bool anyWheelBent = false;
    for (const auto& wd : hitDmg.wheels) {
        if (std::abs(wd.bent_camber_rad) > 1.0e-4f || std::abs(wd.bent_toe_rad) > 1.0e-4f) {
            anyWheelBent = true;
        }
    }
    CHECK(anyWheelBent);
    // Continue stepping with water enabled and bent wheel(s) to confirm no lock deadlock/abort.
    for (int i = 0; i < 15; ++i) {
        CHECK(pw->stepFixed(1.0f / 60.0f));
    }
    CHECK(pw->waterInteractionSample().valid);

    // Phase 1A regression: setSnowAccumulationSystem() must NOT silently reset vehicle damage
    pw->setSnowAccumulationSystem(nullptr);
    const auto afterSnowSetterDmg = pw->vehicleDamageState();
    CHECK(afterSnowSetterDmg.impact_count == hitDmg.impact_count);
    CHECK(afterSnowSetterDmg.zone_front == hitDmg.zone_front);
    CHECK(afterSnowSetterDmg.engine_disabled);
    CHECK(afterSnowSetterDmg.engine_health == hitDmg.engine_health);

    // Recovery/reset must restore pristine damage state & drivable engine
    pw->recoverVehicleInPlace();
    const auto resetDmg = pw->vehicleDamageState();
    CHECK(resetDmg.impact_count == 0u);
    CHECK(resetDmg.zone_front == 0.0f);
    CHECK(resetDmg.maxImpactStrength() == 0.0f);
    CHECK(resetDmg.engine_health == 1.0f);
    CHECK(!resetDmg.engine_disabled);
    CHECK(!resetDmg.front_wheels_jammed);
    CHECK(pw->stepFixed(1.0f / 60.0f));
    CHECK(pw->vehicleTelemetry().engine_rpm > 0.0f);
    for (const auto& wd : resetDmg.wheels) {
        CHECK(wd.health == 1.0f);
        CHECK(wd.tire_deflation == 0.0f);
        CHECK(wd.bent_camber_rad == 0.0f);
        CHECK(wd.bent_toe_rad == 0.0f);
    }
}

void testStepFixedSyncsInterpolatedRenderPose() {
    std::string error;
    TerrainConfig flatCfg{};
    flatCfg.sample_count_x = 65;
    flatCfg.sample_count_z = 65;
    flatCfg.cell_size = 1.0f;
    flatCfg.origin_x = -32.0f;
    flatCfg.origin_z = -32.0f;
    TerrainData flatTerrain{};
    flatTerrain.config = flatCfg;
    flatTerrain.heights.resize(static_cast<std::size_t>(flatCfg.sample_count_x) * flatCfg.sample_count_z, 0.0f);

    auto world = PhysicsWorld::create(PhysicsConfig{}, error);
    CHECK(world.has_value());
    CHECK(world->createTerrainCollider(flatTerrain, error));
    VehicleSuspensionConfig vCfg{};
    vCfg.chassis.initial_position = {0.0f, 1.5f, 4.0f};
    CHECK(world->createSuspendedVehicle(vCfg, error));
    world->setPaused(false);
    world->setFourWheelDrive(true);
    world->setDriveTarget(0.85f);

    // Step directly with stepFixed (as in --benchmark mode) without calling stepFrame().
    for (int i = 0; i < 90; ++i) {
        CHECK(world->stepFixed(1.0f / 60.0f));
    }

    const auto livePos = world->chassisPosition();
    const auto interpPos = world->interpolatedChassisPosition();
    const auto liveMat = world->chassisWorldMatrix();
    const auto interpMat = world->interpolatedChassisWorldMatrix();

    // Vehicle must have fallen to terrain and driven forward (-Z), and interpolated pose must match live pose.
    CHECK(livePos[1] < 1.0f);
    CHECK(livePos[2] < 3.0f);
    CHECK(std::abs(interpPos[0] - livePos[0]) < 1.0e-4f);
    CHECK(std::abs(interpPos[1] - livePos[1]) < 1.0e-4f);
    CHECK(std::abs(interpPos[2] - livePos[2]) < 1.0e-4f);
    CHECK(std::abs(interpMat[12] - liveMat[12]) < 1.0e-4f);
    CHECK(std::abs(interpMat[13] - liveMat[13]) < 1.0e-4f);
    CHECK(std::abs(interpMat[14] - liveMat[14]) < 1.0e-4f);

    // Wheel interpolated matrices must also match live wheel transforms.
    for (std::size_t w = 0; w < 4; ++w) {
        const auto liveW = world->wheelWorldMatrix(w);
        const auto interpW = world->interpolatedWheelWorldMatrix(w);
        CHECK(std::abs(interpW[12] - liveW[12]) < 1.0e-4f);
        CHECK(std::abs(interpW[13] - liveW[13]) < 1.0e-4f);
        CHECK(std::abs(interpW[14] - liveW[14]) < 1.0e-4f);
    }
}

} // namespace

int main() {
    testLifecycleAndValidation();
    testChassisFallsAndRestsOnTerrain();
    testFixedTimestepAccumulatorAndSpikeClamping();
    testVehicleConstraintSuspensionAndSettling();
    testPauseAndResumeBehavior();
    testVehicleTelemetryReadOnlyAndPauseFreeze();
    testFrontWheelSteering();
    testPreSimulationVehiclePlacement();
    testRollingResistanceAndSlopeBehavior();
    testAttitudeAndTerrainSlopeTelemetry();
    testYawRotationAndFullSceneReset();
    testDrivingControlsAndTransmission();
    testCenterOfMassAndRolloverTelemetry();
    testHandbrakeBehavior();
    testFixedStepRenderInterpolation();
    testHighSpeedStepSteeringAndRolloverResistance();
    testProgressiveLateralGripAndSlipTracks();
    testWaterBuoyancyAndReset();
    testDrivetrain2H4HAndDiffLocks();
    testVehicleDamageBoulderImpactAndReset();
    testStepFixedSyncsInterpolatedRenderPose();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All PhysicsWorld tests passed.\n";
    return 0;
}
