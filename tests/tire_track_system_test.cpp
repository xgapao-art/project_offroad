#include "physics/PhysicsWorld.hpp"
#include "world/TerrainGenerator.hpp"
#include "world/TireTrackSystem.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++gFailures;
    }
}

std::array<offroad::world::WheelContactSample, 4> makeCarSamples(
    float centerX,
    float centerZ,
    float yawRad,
    bool hasContact = true,
    float speedMps = 5.0f,
    float longSlip = 0.02f,
    float latSlipDeg = 0.0f,
    bool brake = false,
    bool handbrake = false) {
    // Vehicle local: +X = right, -Z = forward.
    const float sinY = std::sin(yawRad);
    const float cosY = std::cos(yawRad);
    const std::array<float, 3> right{cosY, 0.0f, -sinY};
    const std::array<float, 3> forward{-sinY, 0.0f, -cosY};

    constexpr float kHalfTrack = 0.78f;
    constexpr float kFrontZ = -1.25f;
    constexpr float kRearZ = 1.25f;
    const std::array<std::array<float, 2>, 4> localOffsets{{
        {{-kHalfTrack, kFrontZ}}, // FL
        {{kHalfTrack, kFrontZ}},  // FR
        {{-kHalfTrack, kRearZ}},  // RL
        {{kHalfTrack, kRearZ}},   // RR
    }};

    std::array<offroad::world::WheelContactSample, 4> samples{};
    for (std::size_t i = 0; i < 4; ++i) {
        const float lx = localOffsets[i][0];
        const float lz = localOffsets[i][1];
        // world offset = lx * right + lz * (-forward)
        const float wx = centerX + lx * cosY + lz * sinY;
        const float wz = centerZ - lx * sinY + lz * cosY;

        auto& s = samples[i];
        s.has_contact = hasContact;
        s.contact_pos = {wx, 0.0f, wz};
        s.contact_normal = {0.0f, 1.0f, 0.0f};
        s.contact_longitudinal = forward;
        s.contact_lateral = right;
        s.wheel_width_m = 0.260f;
        s.normal_load_n = 4800.0f;
        s.longitudinal_slip = longSlip;
        s.lateral_slip_deg = latSlipDeg;
        s.angular_velocity_rad_s = speedMps / 0.40f;
        s.brake_active = brake;
        s.handbrake_active = (i >= 2) ? handbrake : false;
        s.vehicle_speed_mps = speedMps;
    }
    return samples;
}

void testStraightLineTwoSideSeparationAndFourWheels() {
    offroad::world::TireTrackSystem sys;
    for (int step = 0; step <= 120; ++step) {
        const float z = -0.05f * static_cast<float>(step);
        sys.update(makeCarSamples(0.0f, z, 0.0f));
    }
    const auto segs = sys.consumePendingSegments();
    check(!segs.empty(), "straight driving emits segments");

    std::array<std::size_t, 4> counts{0, 0, 0, 0};
    for (const auto& seg : segs) {
        check(seg.wheel_index < 4, "valid wheel_index");
        ++counts[seg.wheel_index];
        const float expectedX = (seg.wheel_index % 2 == 0) ? -0.78f : 0.78f;
        check(std::abs(seg.start_pos[0] - expectedX) < 1e-4f, "left/right lateral separation start");
        check(std::abs(seg.end_pos[0] - expectedX) < 1e-4f, "left/right lateral separation end");
    }
    for (std::size_t i = 0; i < 4; ++i) {
        check(counts[i] >= 45 && counts[i] <= 61,
              "all 4 wheels independently generate ~0.10m segments over 6m");
    }
}

void testCurvedTrajectoriesAndDirectionChange() {
    offroad::world::TireTrackSystem sys;
    float x = 0.0f;
    float z = 0.0f;
    float yaw = 0.0f;
    for (int step = 0; step < 80; ++step) {
        const float ds = 0.10f;
        yaw += 0.03f;
        x -= std::sin(yaw) * ds;
        z -= std::cos(yaw) * ds;
        sys.update(makeCarSamples(x, z, yaw, true, 6.0f, 0.05f, 8.0f));
    }
    const auto segs = sys.consumePendingSegments();
    check(segs.size() >= 80, "curved trajectory emits smooth segments for all 4 wheels");

    bool lateralChanged = false;
    for (const auto& seg : segs) {
        const float dotLat =
            seg.start_lateral[0] * seg.end_lateral[0] +
            seg.start_lateral[2] * seg.end_lateral[2];
        if (dotLat < 0.999f) {
            lateralChanged = true;
            break;
        }
    }
    check(lateralChanged, "curved trajectory updates lateral direction across segments");
}

void testReverseMovement() {
    offroad::world::TireTrackSystem sys;
    for (int step = 0; step <= 40; ++step) {
        const float z = +0.10f * static_cast<float>(step);
        sys.update(makeCarSamples(0.0f, z, 0.0f, true, 3.0f));
    }
    const auto segs = sys.consumePendingSegments();
    check(segs.size() >= 40, "reverse driving emits continuous segments");
    bool movedPositiveZ = false;
    for (const auto& seg : segs) {
        if (seg.end_pos[2] > seg.start_pos[2]) {
            movedPositiveZ = true;
        }
    }
    check(movedPositiveZ, "reverse segments progress in +Z");
}

void testAirborneGaps() {
    offroad::world::TireTrackSystem sys;
    for (int step = 0; step <= 10; ++step) {
        sys.update(makeCarSamples(0.0f, -0.10f * static_cast<float>(step), 0.0f, true));
    }
    const auto beforeJump = sys.consumePendingSegments();
    check(!beforeJump.empty(), "segments generated before jump");

    // Airborne for 2 meters
    for (int step = 11; step <= 30; ++step) {
        sys.update(makeCarSamples(0.0f, -0.10f * static_cast<float>(step), 0.0f, false));
    }
    check(sys.pendingSegments().empty(), "no segments emitted while airborne");

    // Land at z = -3.1 .. -4.5
    for (int step = 31; step <= 45; ++step) {
        sys.update(makeCarSamples(0.0f, -0.10f * static_cast<float>(step), 0.0f, true));
    }
    const auto afterJump = sys.consumePendingSegments();
    check(!afterJump.empty(), "segments resume after landing");
    for (const auto& seg : afterJump) {
        const float dz = std::abs(seg.end_pos[2] - seg.start_pos[2]);
        check(dz < 1.0f, "airborne gap is not bridged by a giant segment");
    }
}

void testStationaryNoDuplicates() {
    offroad::world::TireTrackSystem sys;
    for (int step = 0; step < 120; ++step) {
        const float jitter = (step % 2 == 0) ? 0.005f : -0.005f;
        sys.update(makeCarSamples(jitter, jitter, 0.0f, true, 0.0f, 0.0f, 0.0f));
    }
    check(sys.pendingSegments().empty(), "stationary micro-jitter generates zero segments");
    check(sys.totalSegmentsGenerated() == 0, "totalSegmentsGenerated remains 0 while stationary");
}

void testResetClearing() {
    offroad::world::TireTrackSystem sys;
    for (int step = 0; step <= 20; ++step) {
        sys.update(makeCarSamples(0.0f, -0.10f * static_cast<float>(step), 0.0f));
    }
    check(!sys.pendingSegments().empty(), "segments exist before reset");
    check(sys.totalSegmentsGenerated() > 0, "totalSegmentsGenerated > 0 before reset");

    sys.reset();
    check(sys.pendingSegments().empty(), "pendingSegments cleared on reset");
    check(sys.totalSegmentsGenerated() == 0, "totalSegmentsGenerated cleared on reset");

    // First sample after reset only establishes anchor, no segment connecting to old pose
    sys.update(makeCarSamples(10.0f, 10.0f, 0.0f));
    check(sys.pendingSegments().empty(), "first sample after reset sets fresh anchor only");
}

void testSlipAndBrakeIntensityAndWidth() {
    offroad::world::TireTrackSystem sys;
    // Rolling baseline
    sys.update(makeCarSamples(0.0f, 0.0f, 0.0f, true, 8.0f, 0.01f, 0.5f, false, false));
    sys.update(makeCarSamples(0.0f, -0.35f, 0.0f, true, 8.0f, 0.01f, 0.5f, false, false));
    const auto normalSegs = sys.consumePendingSegments();
    check(normalSegs.size() == 4, "baseline emits 4 wheel segments");

    // Heavy handbrake + slip
    sys.reset();
    sys.update(makeCarSamples(0.0f, 0.0f, 0.0f, true, 8.0f, 0.85f, 20.0f, true, true));
    sys.update(makeCarSamples(0.0f, -0.35f, 0.0f, true, 8.0f, 0.85f, 20.0f, true, true));
    const auto slipSegs = sys.consumePendingSegments();
    check(slipSegs.size() == 4, "slip/handbrake emits 4 wheel segments");

    if (normalSegs.size() == 4 && slipSegs.size() == 4) {
        check(slipSegs[2].slip_intensity > normalSegs[2].slip_intensity,
              "rear handbrake+slip increases slip_intensity");
        check(slipSegs[2].width_m > normalSegs[2].width_m,
              "higher slip widens track segment");
    }
}

void testDeterminism() {
    auto runSequence = []() {
        offroad::world::TireTrackSystem sys;
        for (int step = 0; step <= 50; ++step) {
            const float t = static_cast<float>(step) * 0.1f;
            sys.update(makeCarSamples(std::sin(t * 0.3f), -t, t * 0.05f, true, 5.0f, 0.1f, 3.0f));
        }
        return sys.consumePendingSegments();
    };
    const auto a = runSequence();
    const auto b = runSequence();
    check(a.size() == b.size() && !a.empty(), "deterministic segment count");
    if (a.size() == b.size()) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            check(a[i].start_pos == b[i].start_pos &&
                  a[i].end_pos == b[i].end_pos &&
                  a[i].width_m == b[i].width_m &&
                  a[i].compaction_intensity == b[i].compaction_intensity &&
                  a[i].slip_intensity == b[i].slip_intensity &&
                  a[i].wheel_index == b[i].wheel_index,
                  "deterministic segment fields");
        }
    }
}

void testPhysicsWorldIntegration() {
    std::string error;
    offroad::world::TerrainConfig terrainCfg{};
    terrainCfg.seed = 1337;
    const auto terrain = offroad::world::generateTestTerrain(terrainCfg, error);
    check(terrain.has_value(), "generateTestTerrain succeeds");
    if (!terrain.has_value()) {
        return;
    }

    offroad::physics::PhysicsConfig physCfg{};
    physCfg.start_paused = false;

    auto world = offroad::physics::PhysicsWorld::create(physCfg, error);
    check(world.has_value(), "PhysicsWorld::create succeeds");
    if (!world.has_value()) {
        return;
    }
    check(world->createTerrainCollider(*terrain, error), "createTerrainCollider succeeds");

    offroad::physics::VehicleSuspensionConfig vehCfg{};
    check(world->createSuspendedVehicle(vehCfg, error), "createSuspendedVehicle succeeds");

    offroad::world::TireTrackSystem trackSystem;
    world->setTireTrackSystem(&trackSystem);

    // Let vehicle settle and drive forward
    for (int i = 0; i < 60; ++i) {
        check(world->stepFixed(physCfg.fixed_timestep_seconds), "settle stepFixed succeeds");
    }
    world->setDriveTarget(0.8f);
    for (int i = 0; i < 180; ++i) {
        check(world->stepFixed(physCfg.fixed_timestep_seconds), "drive stepFixed succeeds");
    }

    const auto segs = trackSystem.consumePendingSegments();
    check(!segs.empty(), "PhysicsWorld driving feeds TireTrackSystem segments");

    std::array<bool, 4> wheelSeen{false, false, false, false};
    for (const auto& s : segs) {
        if (s.wheel_index < 4) {
            wheelSeen[s.wheel_index] = true;
        }
    }
    check(wheelSeen[0] && wheelSeen[1] && wheelSeen[2] && wheelSeen[3],
          "all 4 Jolt wheels produce tire track segments");

    const auto samples = world->wheelContactSamples();
    check(samples[0].has_contact, "wheelContactSamples exposes contact");
    const auto telem = world->vehicleTelemetry();
    check(telem.wheels[0].has_contact, "WheelTelemetry exposes contact_longitudinal/lateral");

    // Verify wheelContactSamples projects contact_pos onto wheel centerline while
    // preserving longitudinal/vertical components and leaving physics telemetry untouched.
    for (std::size_t w = 0; w < 4; ++w) {
        if (!samples[w].has_contact || !telem.wheels[w].has_contact) {
            continue;
        }
        const auto wm = world->wheelWorldMatrix(w);
        const float dx = samples[w].contact_pos[0] - wm[12];
        const float dy = samples[w].contact_pos[1] - wm[13];
        const float dz = samples[w].contact_pos[2] - wm[14];
        const float latOffset =
            dx * samples[w].contact_lateral[0] +
            dy * samples[w].contact_lateral[1] +
            dz * samples[w].contact_lateral[2];
        check(std::abs(latOffset) < 1e-4f,
              "wheelContactSamples removes lateral cylinder-shoulder offset");

        const float rx = samples[w].contact_pos[0] - telem.wheels[w].contact_point_world[0];
        const float ry = samples[w].contact_pos[1] - telem.wheels[w].contact_point_world[1];
        const float rz = samples[w].contact_pos[2] - telem.wheels[w].contact_point_world[2];
        const float longDiff =
            rx * samples[w].contact_longitudinal[0] +
            ry * samples[w].contact_longitudinal[1] +
            rz * samples[w].contact_longitudinal[2];
        const float normDiff =
            rx * samples[w].contact_normal[0] +
            ry * samples[w].contact_normal[1] +
            rz * samples[w].contact_normal[2];
        check(std::abs(longDiff) < 1e-4f,
              "longitudinal contact component preserved relative to Jolt contact");
        check(std::abs(normDiff) < 1e-4f,
              "normal/vertical contact component preserved relative to Jolt contact");
    }

    check(world->resetScene(error), "resetScene succeeds");
    check(trackSystem.pendingSegments().empty(), "resetScene clears TireTrackSystem pendingSegments");
    check(trackSystem.totalSegmentsGenerated() == 0, "resetScene clears TireTrackSystem total count");
}

void testSlipDegradationAndOverwrite() {
    offroad::world::TireTrackSystem sys;

    // 1. Low-slip rolling over [0, 0] -> [0, -0.5]: preserves crisp tread (slip_intensity < 0.15)
    for (int step = 0; step <= 5; ++step) {
        auto samples = makeCarSamples(0.0f, -0.10f * static_cast<float>(step), 0.0f, true, 4.0f, 0.01f, 0.0f);
        for (auto& s : samples) {
            s.wheel_radius_m = 0.389f;
            s.contact_longitudinal_speed_mps = 4.0f;
            s.has_contact_longitudinal_speed = true;
            s.angular_velocity_rad_s = 4.0f / 0.389f;
        }
        sys.update(samples);
    }
    const auto cleanSegs = sys.consumePendingSegments();
    check(!cleanSegs.empty(), "low-slip rolling emits track segments");
    float maxCleanSlip = 0.0f;
    for (const auto& seg : cleanSegs) {
        maxCleanSlip = std::max(maxCleanSlip, seg.slip_intensity);
    }
    check(maxCleanSlip < 0.15f, "low-slip rolling keeps slip_intensity < 0.15 (crisp tread)");

    // 2. Stationary / crawling wheelspin over the existing clean track at z = -0.5:
    //    even with Jolt longitudinal_slip = 0 and sand_factor = 0 (mud/snow),
    //    kinematic spin |omega * r - v_long| / max(|v_long|, 0.5) pushes slip_intensity -> 1.0
    auto spinSamples = makeCarSamples(0.0f, -0.50f, 0.0f, true, 0.05f, 0.0f, 0.0f);
    for (auto& s : spinSamples) {
        s.wheel_radius_m = 0.389f;
        s.contact_longitudinal_speed_mps = 0.05f;
        s.has_contact_longitudinal_speed = true;
        s.angular_velocity_rad_s = 12.0f; // ~4.67 m/s rim speed while nearly stationary
        s.sand_factor = 0.0f;
    }
    sys.update(spinSamples);
    const auto spinSegs = sys.consumePendingSegments();
    check(spinSegs.size() == 4, "stationary/crawling wheelspin stamps all 4 wheel patches");
    for (const auto& seg : spinSegs) {
        check(seg.slip_intensity >= 0.85f,
              "high wheelspin pushes slip_intensity >= 0.85 (erases lugs)");
        check(seg.slip_intensity > maxCleanSlip,
              "re-spinning over clean track emits higher slip for VK_BLEND_OP_MAX overwrite");
    }

    // 3. High-speed wheelspin while moving also pushes slip_intensity -> 1.0
    sys.reset();
    for (int step = 0; step <= 2; ++step) {
        auto fastSpin = makeCarSamples(0.0f, -0.15f * static_cast<float>(step), 0.0f, true, 6.0f, 0.0f, 0.0f);
        for (auto& s : fastSpin) {
            s.wheel_radius_m = 0.389f;
            s.contact_longitudinal_speed_mps = 6.0f;
            s.has_contact_longitudinal_speed = true;
            s.angular_velocity_rad_s = 32.0f; // ~12.45 m/s rim speed vs 6.0 m/s ground speed
        }
        sys.update(fastSpin);
    }
    const auto fastSpinSegs = sys.consumePendingSegments();
    check(!fastSpinSegs.empty(), "high-speed wheelspin emits segments");
    for (const auto& seg : fastSpinSegs) {
        check(seg.slip_intensity >= 0.85f, "high-speed wheelspin drives slip_intensity >= 0.85");
    }
}

void testSnowfallDecayAndZeroSnowNoOp() {
    offroad::world::TireTrackSystem sys;
    for (int step = 0; step <= 20; ++step) {
        auto s = makeCarSamples(0.0f, -0.15f * static_cast<float>(step), 0.0f, true, 4.0f, 0.25f, 0.0f);
        for (auto& w : s) {
            w.sand_factor = 0.8f;
            w.wheel_sinkage_m = 0.08f;
        }
        sys.update(s);
    }
    const float initialDepth = sys.sampleRutDepth(-0.78f, -1.75f);
    check(initialDepth > 0.05f, "rut depth carved before snowfall");

    // Zero snowfall must leave ruts completely intact
    sys.applySnowfallDecay(0.0f);
    check(std::abs(sys.sampleRutDepth(-0.78f, -1.75f) - initialDepth) < 1.0e-5f,
          "zero snowfall preserves existing rut depth");

    // Sustained ~18 cm fresh snowfall buries old ruts down to 0
    for (int i = 0; i < 36; ++i) {
        sys.applySnowfallDecay(0.005f);
    }
    check(sys.sampleRutDepth(-0.78f, -1.75f) == 0.0f,
          "sustained ~18 cm fresh snowfall buries CPU rut depth to 0");

    // Multi-tile stamping across distant 32x32 rut tiles, partial decay, full decay, and re-stamping
    offroad::world::TireTrackSegment segA{};
    segA.start_pos = {-32.0f, 0.0f, -28.0f};
    segA.end_pos = {-28.0f, 0.0f, -28.0f};
    segA.width_m = 0.35f;
    segA.compaction_intensity = 0.8f;
    offroad::world::TireTrackSegment segB{};
    segB.start_pos = {22.0f, 0.0f, 18.0f};
    segB.end_pos = {26.0f, 0.0f, 18.0f};
    segB.width_m = 0.35f;
    segB.compaction_intensity = 0.8f;
    sys.stampDirectSegment(segA, 1.0f);
    sys.stampDirectSegment(segB, 1.0f);

    const float depthA0 = sys.sampleRutDepth(-30.0f, -28.0f);
    const float depthB0 = sys.sampleRutDepth(24.0f, 18.0f);
    check(depthA0 > 0.02f && depthB0 > 0.02f, "multi-tile direct segments stamp non-zero rut depths");

    sys.applySnowfallDecay(0.04f);
    const float depthA1 = sys.sampleRutDepth(-30.0f, -28.0f);
    const float depthB1 = sys.sampleRutDepth(24.0f, 18.0f);
    check(depthA1 > 0.0f && depthA1 < depthA0, "partial decay reduces tile A rut depth");
    check(depthB1 > 0.0f && depthB1 < depthB0, "partial decay reduces tile B rut depth");

    for (int i = 0; i < 40; ++i) {
        sys.applySnowfallDecay(0.005f);
    }
    check(sys.sampleRutDepth(-30.0f, -28.0f) == 0.0f && sys.sampleRutDepth(24.0f, 18.0f) == 0.0f,
          "full snowfall decay clears all active rut tiles");

    // Re-stamping after full decay reactivates tile and decays cleanly again
    sys.stampDirectSegment(segB, 1.0f);
    check(sys.sampleRutDepth(24.0f, 18.0f) > 0.02f, "re-stamping after full decay reactivates tile");
    for (int i = 0; i < 40; ++i) {
        sys.applySnowfallDecay(0.005f);
    }
    check(sys.sampleRutDepth(24.0f, 18.0f) == 0.0f, "re-activated tile decays back to 0");
}

} // namespace

int main() {
    testStraightLineTwoSideSeparationAndFourWheels();
    testCurvedTrajectoriesAndDirectionChange();
    testReverseMovement();
    testAirborneGaps();
    testStationaryNoDuplicates();
    testResetClearing();
    testSlipAndBrakeIntensityAndWidth();
    testDeterminism();
    testPhysicsWorldIntegration();
    testSlipDegradationAndOverwrite();
    testSnowfallDecayAndZeroSnowNoOp();

    if (gFailures == 0) {
        std::cout << "ALL TIRE TRACK TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " TIRE TRACK TEST(S) FAILED\n";
    return 1;
}
