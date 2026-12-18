#include "world/ExhaustSmokeSystem.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/TerrainGenerator.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++gFailures;
    }
}

offroad::world::ExhaustSmokeInput makeInput(
    float throttle,
    float rpm,
    float load,
    float posX = 0.0f,
    float posZ = 0.0f
) {
    offroad::world::ExhaustSmokeInput in{};
    in.throttle = throttle;
    in.engine_rpm = rpm;
    in.acoustic_load = load;
    in.chassis_world_matrix[12] = posX;
    in.chassis_world_matrix[14] = posZ;
    return in;
}

void testIdleVsSurgeAndRelease() {
    offroad::world::ExhaustSmokeSystem idleSys;
    const auto idleIn = makeInput(0.0f, 900.0f, 0.0f);
    for (int i = 0; i < 120; ++i) {
        idleSys.update(idleIn, 1.0f / 60.0f);
    }
    const std::size_t idleEmitted = idleSys.totalEmittedCount();
    check(idleEmitted >= 4 && idleEmitted <= 10,
          "idle emits ~2-4 particles/sec over 2s");

    float maxIdleDarkness = 0.0f;
    for (const auto& p : idleSys.particles()) {
        if (p.active) {
            maxIdleDarkness = std::max(maxIdleDarkness, p.darkness);
        }
    }
    check(maxIdleDarkness < 0.40f, "idle produces light gray haze");

    // Rapid acceleration surge
    offroad::world::ExhaustSmokeSystem surgeSys;
    surgeSys.update(makeInput(0.0f, 900.0f, 0.0f), 1.0f / 60.0f);
    const auto surgeIn = makeInput(1.0f, 2600.0f, 0.95f);
    for (int i = 0; i < 60; ++i) {
        surgeSys.update(surgeIn, 1.0f / 60.0f);
    }
    const std::size_t surgeEmitted = surgeSys.totalEmittedCount();
    check(surgeEmitted > 35, "rapid throttle surge emits dense cloud");

    float maxSurgeDarkness = 0.0f;
    for (const auto& p : surgeSys.particles()) {
        if (p.active) {
            maxSurgeDarkness = std::max(maxSurgeDarkness, p.darkness);
        }
    }
    check(maxSurgeDarkness > 0.75f, "high load produces dark diesel smoke");

    // Release throttle -> emission rate drops smoothly
    const float rateAtSurge = surgeSys.currentEmissionRatePerSec();
    const auto releaseIn = makeInput(0.0f, 900.0f, 0.0f);
    for (int i = 0; i < 60; ++i) {
        surgeSys.update(releaseIn, 1.0f / 60.0f);
    }
    check(surgeSys.currentEmissionRatePerSec() < rateAtSurge * 0.35f,
          "throttle release drops emission rate");
}

void testWorldPositionIndependenceGrowthAndDecay() {
    offroad::world::ExhaustSmokeSystem sys;
    const auto in0 = makeInput(0.8f, 2200.0f, 0.8f, 10.0f, 20.0f);
    for (int i = 0; i < 15; ++i) {
        sys.update(in0, 1.0f / 60.0f);
    }
    check(sys.activeCount() > 0, "particles emitted at vehicle pose");

    std::size_t trackedIdx = 0;
    bool found = false;
    for (std::size_t i = 0; i < sys.particles().size(); ++i) {
        if (sys.particles()[i].active) {
            trackedIdx = i;
            found = true;
            break;
        }
    }
    check(found, "found active particle");
    const auto p0 = sys.particles()[trackedIdx];
    // Exhaust local pos is {-0.62, 0.31, 1.96} + 0.09 m along exhaust_local_dir added to {10, 0, 20}
    check(std::abs(p0.pos[0] - 9.37f) < 0.8f && std::abs(p0.pos[2] - 22.05f) < 1.5f,
          "particle spawned just beyond world tailpipe outlet");

    // Move vehicle far away and stop engine; existing particle stays near old world coords and grows
    auto movedIn = makeInput(0.0f, 0.0f, 0.0f, 80.0f, -50.0f);
    movedIn.engine_running = false;
    for (int i = 0; i < 30; ++i) {
        sys.update(movedIn, 1.0f / 60.0f);
    }
    const auto pLater = sys.particles()[trackedIdx];
    check(pLater.active, "existing particle survives engine stop");
    check(std::abs(pLater.pos[0] - 9.38f) < 3.0f,
          "particle remains in world space independent of moved vehicle");
    check(pLater.current_size_m > p0.current_size_m, "particle grows over time");
    check(pLater.current_alpha < p0.current_alpha, "particle fades over time");

    // Wait out max lifetime -> all particles expire
    for (int i = 0; i < 240; ++i) {
        sys.update(movedIn, 1.0f / 60.0f);
    }
    check(sys.activeCount() == 0, "all particles expire after max lifetime");
}

void testPauseResetCapacityDeterminismAndSafety() {
    // Pause freezes simulation and emission
    offroad::world::ExhaustSmokeSystem sys;
    const auto runIn = makeInput(1.0f, 3000.0f, 0.9f);
    for (int i = 0; i < 30; ++i) {
        sys.update(runIn, 1.0f / 60.0f);
    }
    const std::size_t countBeforePause = sys.activeCount();
    const std::uint64_t emittedBeforePause = sys.totalEmittedCount();
    auto pausedIn = runIn;
    pausedIn.paused = true;
    for (int i = 0; i < 60; ++i) {
        sys.update(pausedIn, 1.0f / 60.0f);
    }
    check(sys.activeCount() == countBeforePause &&
          sys.totalEmittedCount() == emittedBeforePause,
          "paused state freezes particles and stops emission");

    // Reset clears entire pool
    sys.reset();
    check(sys.activeCount() == 0 && sys.totalEmittedCount() == 0,
          "reset clears all particles and counters");

    // Exceeding capacity (512) recycles safely without exceeding 512
    for (int i = 0; i < 900; ++i) {
        sys.update(runIn, 1.0f / 60.0f);
    }
    check(sys.activeCount() <= offroad::world::ExhaustSmokeSystem::kMaxParticles,
          "activeCount never exceeds kMaxParticles (512)");
    check(sys.totalEmittedCount() > offroad::world::ExhaustSmokeSystem::kMaxParticles,
          "capacity exceeded and recycled cleanly");

    // Determinism
    auto runSeq = []() {
        offroad::world::ExhaustSmokeSystem a;
        const auto in = makeInput(0.7f, 2000.0f, 0.7f, 2.0f, -3.0f);
        for (int i = 0; i < 60; ++i) {
            a.update(in, 1.0f / 60.0f);
        }
        return a;
    };
    const auto s1 = runSeq();
    const auto s2 = runSeq();
    check(s1.activeCount() == s2.activeCount() &&
          s1.totalEmittedCount() == s2.totalEmittedCount(),
          "deterministic particle counts");

    // NaN / Inf / invalid inputs
    offroad::world::ExhaustSmokeInput bad{};
    bad.throttle = std::nanf("");
    bad.engine_rpm = std::numeric_limits<float>::infinity();
    bad.acoustic_load = std::nanf("");
    bad.valid = false;
    bad.chassis_world_matrix[0] = std::nanf("");
    bad.vehicle_velocity_mps[1] = std::numeric_limits<float>::infinity();
    sys.update(bad, std::nanf(""));
    sys.update(bad, 1.0f / 60.0f);
    bool allFinite = true;
    for (const auto& p : sys.particles()) {
        if (p.active) {
            if (!std::isfinite(p.pos[0]) || !std::isfinite(p.current_size_m) ||
                !std::isfinite(p.current_alpha)) {
                allFinite = false;
                break;
            }
        }
    }
    check(allFinite, "NaN/Inf/invalid inputs keep particle state finite");
}

void testSharedWindAdvectionAndZeroWind() {
    offroad::world::ExhaustSmokeSystem windySys;
    offroad::world::ExhaustSmokeSystem calmSys;

    offroad::world::WindState strongGust{};
    strongGust.direction_xz = {1.0f, 0.0f};
    strongGust.base_speed_mps = 3.0f;
    strongGust.gust_strength_mps = 5.0f;
    strongGust.effective_speed_mps = 8.0f;
    strongGust.effective_velocity_mps = {8.0f, 0.0f, 0.0f};
    strongGust.turbulence = 0.75f;
    strongGust.accumulated_time_sec = 2.0f;

    offroad::world::WindState zeroWind{};
    zeroWind.effective_velocity_mps = {0.0f, 0.0f, 0.0f};
    zeroWind.turbulence = 0.0f;

    offroad::world::ExhaustSmokeInput inWind{};
    inWind.throttle = 0.8f;
    inWind.engine_rpm = 2600.0f;
    inWind.acoustic_load = 0.8f;
    inWind.wind = strongGust;

    offroad::world::ExhaustSmokeInput inCalm = inWind;
    inCalm.wind = zeroWind;

    for (int i = 0; i < 60; ++i) {
        strongGust.accumulated_time_sec += 1.0f / 60.0f;
        inWind.wind = strongGust;
        windySys.update(inWind, 1.0f / 60.0f);
        calmSys.update(inCalm, 1.0f / 60.0f);
    }

    float avgXWindy = 0.0f;
    float avgXCalm = 0.0f;
    std::size_t countWindy = 0;
    std::size_t countCalm = 0;
    bool allFinite = true;
    for (const auto& p : windySys.particles()) {
        if (p.active) {
            if (!std::isfinite(p.pos[0]) || !std::isfinite(p.pos[1]) || !std::isfinite(p.pos[2])) {
                allFinite = false;
            }
            avgXWindy += p.pos[0];
            ++countWindy;
        }
    }
    for (const auto& p : calmSys.particles()) {
        if (p.active) {
            avgXCalm += p.pos[0];
            ++countCalm;
        }
    }
    check(allFinite && countWindy > 0 && countCalm > 0, "Strong gust smoke remains finite and active");
    check((avgXWindy / static_cast<float>(countWindy)) >
          (avgXCalm / static_cast<float>(countCalm)) + 0.5f,
          "Strong +X wind advects smoke particles along +X");
}

void testUnderwaterBubblesAndSurfacePop() {
    offroad::world::ExhaustSmokeSystem sys;
    auto in = makeInput(0.8f, 3200.0f, 0.7f);
    in.water_enabled = true;
    in.water_level_y = 1.0f; // exhaust at y ~ 0.31 is submerged 0.69 m below surface
    in.water_min_x = -20.0f;
    in.water_min_z = -20.0f;
    in.water_size_x = 40.0f;
    in.water_size_z = 40.0f;

    bool sawBubble = false;
    bool sawSmoke = false;
    bool allBelowSurface = true;
    for (int i = 0; i < 90; ++i) {
        sys.update(in, 1.0f / 60.0f);
        for (const auto& p : sys.particles()) {
            if (!p.active) {
                continue;
            }
            if (p.is_bubble) {
                sawBubble = true;
            } else {
                sawSmoke = true;
            }
            if (p.pos[1] >= in.water_level_y) {
                allBelowSurface = false;
            }
        }
    }
    check(sawBubble && !sawSmoke, "Submerged exhaust emits bubbles and suppresses smoke");
    check(allBelowSurface, "Underwater bubbles pop at water surface and never fly into air");

    // Idle emits fewer bubbles than full throttle
    offroad::world::ExhaustSmokeSystem idleSys;
    auto idleIn = in;
    idleIn.throttle = 0.0f;
    idleIn.engine_rpm = 900.0f;
    idleIn.acoustic_load = 0.0f;
    for (int i = 0; i < 60; ++i) {
        idleSys.update(idleIn, 1.0f / 60.0f);
    }
    check(sys.totalEmittedCount() > idleSys.totalEmittedCount() * 3,
          "Full throttle submerged exhaust emits significantly more bubbles than idle");
}

void testSubmergedExhaustSuppressedUnderIntactIce() {
    offroad::world::TerrainConfig tCfg{};
    std::string err;
    const auto terrain = offroad::world::generateTestTerrain(tCfg, err);
    check(terrain.has_value(), "Terrain generated for exhaust ice test");
    if (!terrain.has_value()) {
        return;
    }

    offroad::world::LagoonIceSystem iceSys;
    auto lagoonCfg = terrain->config.lagoon;
    iceSys.configure(lagoonCfg, &(*terrain));
    iceSys.setUniformThickness(0.18f);

    // Place vehicle submerged inside the deep lagoon under intact ice
    offroad::world::ExhaustSmokeSystem sys;
    auto in = makeInput(0.8f, 3200.0f, 0.7f);
    in.chassis_world_matrix[12] = lagoonCfg.center_x;
    in.chassis_world_matrix[13] = lagoonCfg.water_level_y - 0.8f;
    in.chassis_world_matrix[14] = lagoonCfg.center_z;
    in.water_enabled = true;
    in.water_level_y = lagoonCfg.water_level_y;
    in.water_min_x = lagoonCfg.world_min_x;
    in.water_min_z = lagoonCfg.world_min_z;
    in.water_size_x = lagoonCfg.world_size_x;
    in.water_size_z = lagoonCfg.world_size_z;
    in.ice_system = &iceSys;

    for (int i = 0; i < 60; ++i) {
        sys.update(in, 1.0f / 60.0f);
    }
    check(sys.activeCount() == 0, "Submerged exhaust under intact ice has zero active bubbles/smoke");
    check(sys.totalEmittedCount() == 0, "Submerged exhaust under intact ice emits zero particles");
    check(sys.bubbleSurfaceIntensity() == 0.0f, "No bubble surface intensity under intact ice");
    for (const auto& ev : sys.bubblePopEvents()) {
        check(ev.bubble_radius_m == 0.0f, "No bubble pop events under intact ice");
    }

    // Fracture ice at the exhaust outlet: underwater bubbles now spawn normally
    const auto& cfg = sys.config();
    const float outletX = in.chassis_world_matrix[12] + cfg.exhaust_local_pos[0];
    const float outletZ = in.chassis_world_matrix[14] + cfg.exhaust_local_pos[2];
    iceSys.fractureDisc(outletX, outletZ, 2.5f, 0.0f, -1.0f, 2.0f, 1.0e9f);

    bool sawBubble = false;
    bool sawSmoke = false;
    for (int i = 0; i < 60; ++i) {
        sys.update(in, 1.0f / 60.0f);
        for (const auto& p : sys.particles()) {
            if (!p.active) continue;
            if (p.is_bubble) sawBubble = true;
            else sawSmoke = true;
        }
    }
    check(sawBubble && !sawSmoke, "Submerged exhaust in broken open water emits bubbles and suppresses smoke");

    // Refreeze over already-spawned bubbles: existing bubbles are culled before surfacing through ice
    iceSys.setUniformThickness(0.18f);
    sys.update(in, 1.0f / 60.0f);
    check(sys.activeCount() == 0, "Refrozen intact ice culls existing underwater bubbles");
}

} // namespace

int main() {
    testIdleVsSurgeAndRelease();
    testWorldPositionIndependenceGrowthAndDecay();
    testPauseResetCapacityDeterminismAndSafety();
    testSharedWindAdvectionAndZeroWind();
    testUnderwaterBubblesAndSurfacePop();
    testSubmergedExhaustSuppressedUnderIntactIce();

    if (gFailures == 0) {
        std::cout << "ALL EXHAUST SMOKE TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " EXHAUST SMOKE TEST(S) FAILED\n";
    return 1;
}
