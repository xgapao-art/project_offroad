#include "world/WindSystem.hpp"

#include <algorithm>
#include <cmath>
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

void testDeterminismAndFrameRateIndependence() {
    offroad::world::WindSystem a;
    offroad::world::WindSystem b;

    // Step A at 60 Hz for 5 seconds, step B at 30 Hz for 5 seconds
    for (int i = 0; i < 300; ++i) {
        a.update(1.0f / 60.0f);
    }
    for (int i = 0; i < 150; ++i) {
        b.update(1.0f / 30.0f);
    }

    const auto& sa = a.state();
    const auto& sb = b.state();
    check(std::abs(sa.accumulated_time_sec - sb.accumulated_time_sec) < 1e-4f,
          "Accumulated time matches across 60Hz and 30Hz");
    check(std::abs(sa.direction_xz[0] - sb.direction_xz[0]) < 1e-4f &&
          std::abs(sa.direction_xz[1] - sb.direction_xz[1]) < 1e-4f,
          "Wind direction frame-rate independent");
    check(std::abs(sa.effective_speed_mps - sb.effective_speed_mps) < 1e-3f,
          "Effective wind speed frame-rate independent");
    check(std::abs(sa.gust_strength_mps - sb.gust_strength_mps) < 1e-3f,
          "Gust strength frame-rate independent");
}

void testSmoothDirectionAndGustTransitions() {
    offroad::world::WindSystem wind;
    auto prev = wind.state();
    float maxStepAngleDelta = 0.0f;
    float maxStepGustDelta = 0.0f;
    float minSpeed = 100.0f;
    float maxSpeed = 0.0f;

    for (int i = 0; i < 1200; ++i) { // 20 seconds at 60 Hz
        wind.update(1.0f / 60.0f);
        const auto& cur = wind.state();

        const float dirLen = std::sqrt(cur.direction_xz[0] * cur.direction_xz[0] +
                                       cur.direction_xz[1] * cur.direction_xz[1]);
        check(std::abs(dirLen - 1.0f) < 1e-4f, "Wind direction remains unit length");
        check(std::isfinite(cur.effective_speed_mps) && cur.effective_speed_mps >= 0.0f,
              "Effective speed finite and >= 0");
        check(cur.gust_strength_mps >= 0.0f, "Gust strength >= 0");

        const float dotDir = std::clamp(
            prev.direction_xz[0] * cur.direction_xz[0] + prev.direction_xz[1] * cur.direction_xz[1],
            -1.0f,
            1.0f
        );
        maxStepAngleDelta = std::max(maxStepAngleDelta, std::acos(dotDir));
        maxStepGustDelta = std::max(maxStepGustDelta, std::abs(cur.gust_strength_mps - prev.gust_strength_mps));
        minSpeed = std::min(minSpeed, cur.effective_speed_mps);
        maxSpeed = std::max(maxSpeed, cur.effective_speed_mps);
        prev = cur;
    }

    check(maxStepAngleDelta < 0.02f, "Wind direction changes smoothly per frame");
    check(maxStepGustDelta < 0.20f, "Gust strength changes smoothly per frame");
    check(maxSpeed > minSpeed + 1.0f, "Wind exhibits noticeable gusts over time");
}

void testLargeDeltaClampingAndZeroWind() {
    offroad::world::WindConfig cfg{};
    cfg.max_delta_seconds = 0.10f;
    offroad::world::WindSystem wind(cfg);

    wind.update(10.0f); // Should clamp to 0.10 s
    check(std::abs(wind.state().accumulated_time_sec - 0.10f) < 1e-5f,
          "Large delta time clamped to max_delta_seconds");

    wind.update(std::numeric_limits<float>::quiet_NaN());
    wind.update(-1.0f);
    check(std::abs(wind.state().accumulated_time_sec - 0.10f) < 1e-5f,
          "NaN and negative delta times safely ignored");

    offroad::world::WindConfig zeroCfg{};
    zeroCfg.enabled = false;
    offroad::world::WindSystem zeroWind(zeroCfg);
    zeroWind.update(1.0f / 60.0f);
    check(zeroWind.state().effective_speed_mps == 0.0f &&
          zeroWind.state().effective_velocity_mps[0] == 0.0f &&
          zeroWind.state().effective_velocity_mps[2] == 0.0f &&
          zeroWind.state().turbulence == 0.0f,
          "Disabled wind produces zero velocity and turbulence");
}

void testPauseFreezeAndSmoothResume() {
    offroad::world::WindSystem wind;
    for (int i = 0; i < 120; ++i) {
        wind.update(1.0f / 60.0f);
    }

    const auto pausedState = wind.state();
    // While paused, wind.update is not called (or delta == 0)
    wind.update(0.0f);
    const auto stillPausedState = wind.state();
    check(stillPausedState.accumulated_time_sec == pausedState.accumulated_time_sec,
          "Wind time does not advance while paused");
    check(stillPausedState.effective_speed_mps == pausedState.effective_speed_mps &&
          stillPausedState.gust_strength_mps == pausedState.gust_strength_mps &&
          stillPausedState.direction_xz == pausedState.direction_xz,
          "Wind parameters remain frozen while paused");

    // Resume smoothly and verify continuity
    wind.update(1.0f / 60.0f);
    const auto resumedState = wind.state();
    check(resumedState.accumulated_time_sec > pausedState.accumulated_time_sec,
          "Wind time resumes advancing after unpause");
    check(std::abs(resumedState.effective_speed_mps - pausedState.effective_speed_mps) < 0.10f,
          "Wind resumes smoothly without discontinuity");
}

void testAsymmetricPlantAttackAndRecovery() {
    offroad::world::WindSystem wind;
    check(wind.config().plant_attack_tau_sec < wind.config().plant_recovery_tau_sec,
          "Attack tau is faster than recovery tau");

    bool sawLaggingRecovery = false;
    bool allFinite = true;
    for (int i = 0; i < 1200; ++i) {
        const float prevEff = wind.state().effective_speed_mps;
        wind.update(1.0f / 60.0f);
        const auto& s = wind.state();
        if (!std::isfinite(s.plant_speed_mps) ||
            !std::isfinite(s.plant_velocity_xz[0]) ||
            !std::isfinite(s.plant_velocity_xz[1])) {
            allFinite = false;
        }
        // When wind speed is dropping after a gust, plant_speed_mps lags above effective_speed_mps
        if (s.effective_speed_mps < prevEff && s.plant_speed_mps > s.effective_speed_mps + 0.15f) {
            sawLaggingRecovery = true;
        }
    }
    check(allFinite, "Plant wind velocity remains finite");
    check(sawLaggingRecovery, "Plant wind recovers more slowly than wind drops");
}

void testAirTemperatureTapHoldClampAndReset() {
    offroad::world::WindSystem wind;
    check(std::abs(wind.state().air_temperature_c - 10.0f) < 1e-5f,
          "Default ambient air temperature starts at 10.0 C");

    // Simultaneous press is ignored
    wind.updateTemperatureInput(true, true, 0.05f);
    check(std::abs(wind.state().air_temperature_c - 10.0f) < 1e-5f,
          "Simultaneous + and - presses do not change temperature");
    wind.updateTemperatureInput(false, false, 0.05f);

    // Single tap +1 C, release, then single tap -1 C
    wind.updateTemperatureInput(true, false, 0.016f);
    check(std::abs(wind.state().air_temperature_c - 11.0f) < 1e-5f,
          "Single + tap increments temperature by +1.0 C");
    wind.updateTemperatureInput(true, false, 0.10f); // still within 0.30s delay
    check(std::abs(wind.state().air_temperature_c - 11.0f) < 1e-5f,
          "Short hold before 0.30s repeat delay does not drift");
    wind.updateTemperatureInput(false, false, 0.016f);

    wind.updateTemperatureInput(false, true, 0.016f);
    check(std::abs(wind.state().air_temperature_c - 10.0f) < 1e-5f,
          "Single - tap decrements temperature by -1.0 C");
    wind.updateTemperatureInput(false, false, 0.016f);

    // Continuous hold past 0.30s at 3.0 C/s for 1.0s after delay
    wind.updateTemperatureInput(true, false, 0.016f); // +1 -> 11 C
    for (int i = 0; i < 2; ++i) { // 0.20s within delay
        wind.updateTemperatureInput(true, false, 0.10f);
    }
    check(std::abs(wind.state().air_temperature_c - 11.0f) < 1e-5f,
          "Hold within 0.30s delay does not ramp yet");
    for (int i = 0; i < 11; ++i) { // crosses 0.30s on first step (+0.3C) + 10 more steps = 11 * 0.10s * 3.0 C/s = +3.3 C
        wind.updateTemperatureInput(true, false, 0.10f);
    }
    check(std::abs(wind.state().air_temperature_c - 14.3f) < 0.05f,
          "Holding + past 0.30s ramps at 3.0 C/s");
    wind.updateTemperatureInput(false, false, 0.016f);

    // Clamping upper/lower bounds
    for (int i = 0; i < 300; ++i) {
        wind.updateTemperatureInput(true, false, 0.10f);
    }
    check(std::abs(wind.state().air_temperature_c - 55.0f) < 1e-4f,
          "Temperature clamps to upper bound 55.0 C");
    wind.updateTemperatureInput(false, false, 0.016f);

    for (int i = 0; i < 400; ++i) {
        wind.updateTemperatureInput(false, true, 0.10f);
    }
    check(std::abs(wind.state().air_temperature_c - (-40.0f)) < 1e-4f,
          "Temperature clamps to lower bound -40.0 C");

    wind.reset();
    check(std::abs(wind.state().air_temperature_c - 10.0f) < 1e-5f,
          "Scene reset restores temperature to 10.0 C");
}

void testWaterRippleOffsetAdvancesContinuously() {
    offroad::world::WindSystem wind;
    wind.setGustOverrideMps(2.0f);
    float prevX = wind.state().water_ripple_offset_xz[0];
    float prevZ = wind.state().water_ripple_offset_xz[1];
    float totalDist = 0.0f;
    for (int i = 0; i < 1080; ++i) { // 18 s at 60 Hz (covers benchmark Phase 3 t=12..18s)
        wind.update(1.0f / 60.0f);
        const auto& st = wind.state();
        check(st.effective_speed_mps >= 0.70f,
              "Ambient breeze speed stays non-zero during open-water window");
        const float dx = st.water_ripple_offset_xz[0] - prevX;
        const float dz = st.water_ripple_offset_xz[1] - prevZ;
        totalDist += std::hypot(dx, dz);
        prevX = st.water_ripple_offset_xz[0];
        prevZ = st.water_ripple_offset_xz[1];
    }
    check(totalDist > 2.0f, "Water ripple phase offset advances steadily over 18 s");
}

} // namespace

int main() {
    testDeterminismAndFrameRateIndependence();
    testSmoothDirectionAndGustTransitions();
    testLargeDeltaClampingAndZeroWind();
    testPauseFreezeAndSmoothResume();
    testAsymmetricPlantAttackAndRecovery();
    testAirTemperatureTapHoldClampAndReset();
    testWaterRippleOffsetAdvancesContinuously();

    if (gFailures == 0) {
        std::cout << "ALL WIND SYSTEM TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " WIND SYSTEM TEST(S) FAILED\n";
    return 1;
}
