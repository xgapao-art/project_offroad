#include "audio/AudioClipLoader.hpp"
#include "audio/SampledDieselEngine.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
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

offroad::audio::AudioClipBuffer makeSyntheticStereoClip(
    std::uint32_t sampleRate,
    float durationSeconds,
    float freqHz,
    float amplitude
) {
    offroad::audio::AudioClipBuffer clip{};
    clip.sample_rate = sampleRate;
    clip.channels = 2;
    clip.frame_count = static_cast<std::size_t>(static_cast<float>(sampleRate) * durationSeconds);
    clip.samples.resize(clip.frame_count * 2);
    constexpr float kTwoPi = 6.28318530717958647692f;
    for (std::size_t i = 0; i < clip.frame_count; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sampleRate);
        const float s = amplitude * std::sin(kTwoPi * freqHz * t);
        clip.samples[i * 2 + 0] = s;
        clip.samples[i * 2 + 1] = s;
    }
    return clip;
}

float maxStepDiff(const std::vector<float>& stereo) {
    float maxDiff = 0.0f;
    for (std::size_t i = 2; i < stereo.size(); i += 2) {
        maxDiff = std::max(maxDiff, std::abs(stereo[i] - stereo[i - 2]));
    }
    return maxDiff;
}

float computeRms(const std::vector<float>& stereo) {
    double sumSq = 0.0;
    for (std::size_t i = 0; i < stereo.size(); i += 2) {
        const double s = static_cast<double>(stereo[i]);
        sumSq += s * s;
    }
    return static_cast<float>(std::sqrt(sumSq / static_cast<double>(stereo.size() / 2)));
}

void testIdleLoopBoundaryAndCrossfade() {
    constexpr std::uint32_t kSr = 48000;
    // Deliberately non-integer cycle count so start and end values differ without crossfade
    auto idle = makeSyntheticStereoClip(kSr, 0.505f, 60.0f, 0.5f);
    offroad::audio::SampledDieselEngine engine(&idle, nullptr);

    offroad::audio::AudioTelemetry telem{};
    telem.engine_rpm = 900.0f;
    telem.master_gain = 1.0f;
    engine.setTelemetry(telem);

    // Render 1.2s (crosses loop boundary twice)
    std::vector<float> buf(kSr * 2 * 6 / 5, 0.0f);
    engine.process(buf.data(), buf.size() / 2, kSr);

    check(computeRms(buf) > 0.1f, "idle loop produces audible signal");
    check(maxStepDiff(buf) < 0.05f, "idle loop boundary crossfades without click");
}

void testAccelLayerEnvelopeAndEndFade() {
    constexpr std::uint32_t kSr = 48000;
    auto idle = makeSyntheticStereoClip(kSr, 1.0f, 45.0f, 0.3f);
    auto accel = makeSyntheticStereoClip(kSr, 0.6f, 120.0f, 0.6f);

    offroad::audio::SampledDieselConfig cfg{};
    cfg.accel_attack_seconds = 0.080f;
    cfg.accel_release_seconds = 0.400f;
    cfg.accel_end_fade_seconds = 0.150f;
    offroad::audio::SampledDieselEngine engine(&idle, &accel, cfg);

    offroad::audio::AudioTelemetry telem{};
    telem.engine_rpm = 900.0f;
    telem.throttle = 0.0f;
    engine.setTelemetry(telem);

    // 100 ms idle
    std::vector<float> bufIdle(kSr * 2 / 10, 0.0f);
    engine.process(bufIdle.data(), bufIdle.size() / 2, kSr);
    const float envAtIdle = engine.accelEnvelope();
    check(envAtIdle < 0.01f, "accel envelope stays near 0 at idle");

    // Step throttle -> attack (~80 ms)
    telem.engine_rpm = 2400.0f;
    telem.throttle = 1.0f;
    telem.acoustic_load = 0.9f;
    engine.setTelemetry(telem);

    std::vector<float> bufAttack(kSr * 2 / 10, 0.0f);
    engine.process(bufAttack.data(), bufAttack.size() / 2, kSr);
    check(engine.accelEnvelope() > 0.5f, "accel envelope rises during 80ms attack");
    check(maxStepDiff(bufAttack) < 0.08f, "idle->accel transition is click-free");

    // Advance past 0.6s accel clip end -> safe fadeout & stop without looping
    std::vector<float> bufRest(kSr * 2, 0.0f);
    engine.process(bufRest.data(), bufRest.size() / 2, kSr);
    check(engine.accelFinished(), "accel clip stops cleanly at end without looping");
    check(maxStepDiff(bufRest) < 0.08f, "accel end fadeout is click-free");

    // Release throttle -> slow release (~400 ms)
    const float envBeforeRelease = engine.accelEnvelope();
    telem.throttle = 0.0f;
    telem.engine_rpm = 900.0f;
    telem.acoustic_load = 0.0f;
    engine.setTelemetry(telem);
    std::vector<float> bufRelease(kSr * 2 * 2 / 5, 0.0f); // 400 ms
    engine.process(bufRelease.data(), bufRelease.size() / 2, kSr);
    check(engine.accelEnvelope() < envBeforeRelease && engine.accelEnvelope() < 0.55f,
          "accel envelope decays on throttle release");
}

void testPauseInvalidTelemetryDeterminismAndSampleRates() {
    for (std::uint32_t sr : {44100u, 48000u}) {
        auto idle = makeSyntheticStereoClip(sr, 1.0f, 50.0f, 0.4f);
        auto accel = makeSyntheticStereoClip(sr, 1.0f, 110.0f, 0.5f);

        auto render = [&]() {
            offroad::audio::SampledDieselEngine eng(&idle, &accel);
            offroad::audio::AudioTelemetry t{};
            t.engine_rpm = 1800.0f;
            t.throttle = 0.5f;
            t.acoustic_load = 0.6f;
            eng.setTelemetry(t);
            std::vector<float> out(sr * 2 / 4, 0.0f);
            eng.process(out.data(), out.size() / 2, sr);
            return out;
        };
        check(render() == render(), "deterministic output at 44100 and 48000 Hz");
    }

    // Pause & invalid telemetry
    constexpr std::uint32_t kSr = 48000;
    auto idle = makeSyntheticStereoClip(kSr, 1.0f, 50.0f, 0.4f);
    offroad::audio::SampledDieselEngine engine(&idle, nullptr);
    offroad::audio::AudioTelemetry t{};
    t.engine_rpm = 1200.0f;
    engine.setTelemetry(t);
    std::vector<float> warm(kSr * 2 / 4, 0.0f);
    engine.process(warm.data(), warm.size() / 2, kSr);
    check(computeRms(warm) > 0.05f, "running engine produces audio");

    t.paused = true;
    engine.setTelemetry(t);
    std::vector<float> fade(kSr * 2 / 2, 0.0f);
    engine.process(fade.data(), fade.size() / 2, kSr);
    std::vector<float> tail(kSr * 2 / 10, 0.0f);
    engine.process(tail.data(), tail.size() / 2, kSr);
    check(computeRms(tail) < 1e-4f, "paused state fades to silence");

    offroad::audio::AudioTelemetry bad{};
    bad.engine_rpm = std::nanf("");
    bad.throttle = std::numeric_limits<float>::infinity();
    bad.master_gain = std::nanf("");
    bad.valid = false;
    engine.setTelemetry(bad);
    std::vector<float> safe(kSr * 2 / 10, 0.0f);
    engine.process(safe.data(), safe.size() / 2, kSr);
    bool allFinite = true;
    for (float s : safe) {
        if (!std::isfinite(s) || std::abs(s) > engine.config().max_output_amplitude) {
            allFinite = false;
            break;
        }
    }
    check(allFinite, "NaN/Inf/invalid telemetry produces finite bounded output");

    // Empty / invalid PCM buffers
    offroad::audio::AudioClipBuffer emptyClip{};
    offroad::audio::SampledDieselEngine emptyEngine(&emptyClip, nullptr);
    std::vector<float> silent(256 * 2, 1.0f);
    emptyEngine.process(silent.data(), 256, kSr);
    check(computeRms(silent) == 0.0f, "invalid/empty PCM clip outputs silence safely");

    // Missing WAV file loader test
    std::string err;
    const auto missing = offroad::audio::loadWavClipAsFloat32Stereo(
        "non_existent_audio_file_stage2b.wav", kSr, err);
    check(!missing.has_value() && !err.empty(),
          "AudioClipLoader fails gracefully on missing WAV file");
}

void testSustainedLoadProlongedThrottleAndGearShifts() {
    constexpr std::uint32_t kSr = 48000;
    auto idle = makeSyntheticStereoClip(kSr, 1.0f, 45.0f, 0.25f);
    auto accel = makeSyntheticStereoClip(kSr, 0.6f, 110.0f, 0.50f);
    auto sustained = makeSyntheticStereoClip(kSr, 0.505f, 95.0f, 0.55f);

    offroad::audio::SampledDieselConfig cfg{};
    cfg.accel_attack_seconds = 0.080f;
    cfg.accel_release_seconds = 0.400f;
    cfg.accel_end_fade_seconds = 0.150f;
    offroad::audio::SampledDieselEngine engine(&idle, &accel, cfg, &sustained);

    // 1. Idle baseline
    offroad::audio::AudioTelemetry telem{};
    telem.engine_rpm = 900.0f;
    telem.throttle = 0.0f;
    telem.acoustic_load = 0.0f;
    telem.gear = 1;
    engine.setTelemetry(telem);
    std::vector<float> bufIdle(kSr * 2 / 5, 0.0f);
    engine.process(bufIdle.data(), bufIdle.size() / 2, kSr);
    const float rmsIdle = computeRms(bufIdle);

    // 2. Prolonged constant throttle (1.6s: covers 0.6s transient + 1.0s sustained loop)
    telem.engine_rpm = 2600.0f;
    telem.throttle = 1.0f;
    telem.acoustic_load = 0.90f;
    engine.setTelemetry(telem);
    std::vector<float> bufProlonged(kSr * 2 * 8 / 5, 0.0f);
    engine.process(bufProlonged.data(), bufProlonged.size() / 2, kSr);

    // Measure tail 0.5s after transient finished (sustained loop crossed boundary too)
    std::vector<float> bufSustainedTail(kSr * 2 / 2, 0.0f);
    engine.process(bufSustainedTail.data(), bufSustainedTail.size() / 2, kSr);
    const float rmsSustained = computeRms(bufSustainedTail);

    check(engine.accelFinished(), "transient finished during prolonged throttle");
    check(engine.sustainedEnvelope() > 0.70f,
          "sustained load envelope stays active after transient ends");
    check(rmsSustained > rmsIdle * 1.35f,
          "sustained load keeps engine noticeably louder than idle");
    check(maxStepDiff(bufSustainedTail) < 0.08f,
          "sustained load loop crossfades without clicks");

    // 3. Simulated gear shift (0.25s brief lift + RPM drop, then back on throttle)
    telem.gear = 2;
    telem.engine_rpm = 1900.0f;
    telem.throttle = 0.2f;
    telem.acoustic_load = 0.3f;
    engine.setTelemetry(telem);
    std::vector<float> bufShift(kSr * 2 / 4, 0.0f);
    engine.process(bufShift.data(), bufShift.size() / 2, kSr);
    check(maxStepDiff(bufShift) < 0.08f, "gear shift transition is click-free");

    // 4. Release throttle -> smooth return to idle
    telem.throttle = 0.0f;
    telem.engine_rpm = 900.0f;
    telem.acoustic_load = 0.0f;
    engine.setTelemetry(telem);
    std::vector<float> bufRelease(kSr * 2 * 2, 0.0f);
    engine.process(bufRelease.data(), bufRelease.size() / 2, kSr);
    check(engine.sustainedEnvelope() < 0.10f,
          "sustained load decays smoothly back to idle on throttle release");
}

void testRealWavAssets(const std::filesystem::path& audioDir) {
    constexpr std::uint32_t kSr = 48000;
    std::string err;

    const auto idleMain = offroad::audio::loadWavClipAsFloat32Stereo(
        audioDir / "diesel_candidate03_loop_81p5-87s.wav", kSr, err);
    check(idleMain.has_value() && idleMain->isValid(),
          "decode main idle WAV diesel_candidate03_loop_81p5-87s.wav");

    const auto idleAlt = offroad::audio::loadWavClipAsFloat32Stereo(
        audioDir / "drive2_01_idle_0-6s.wav", kSr, err);
    check(idleAlt.has_value() && idleAlt->isValid(),
          "decode alt idle WAV drive2_01_idle_0-6s.wav");

    const auto accel = offroad::audio::loadWavClipAsFloat32Stereo(
        audioDir / "drive2_acceleration_candidate_09-16s.wav", kSr, err);
    check(accel.has_value() && accel->isValid(),
          "decode accel WAV drive2_acceleration_candidate_09-16s.wav");

    const auto sustained = offroad::audio::loadWavClipAsFloat32Stereo(
        audioDir / "diesel_sustained_load_loop.wav", kSr, err);
    check(sustained.has_value() && sustained->isValid(),
          "decode sustained load WAV diesel_sustained_load_loop.wav");

    if (idleMain && idleAlt && accel && sustained) {
        std::cout << "WAV Assets verified at " << kSr << " Hz:\n"
                  << "  idle_main: " << idleMain->frame_count << " frames ("
                  << (static_cast<double>(idleMain->frame_count) / kSr) << " s)\n"
                  << "  idle_alt:  " << idleAlt->frame_count << " frames ("
                  << (static_cast<double>(idleAlt->frame_count) / kSr) << " s)\n"
                  << "  accel:     " << accel->frame_count << " frames ("
                  << (static_cast<double>(accel->frame_count) / kSr) << " s)\n"
                  << "  sustained: " << sustained->frame_count << " frames ("
                  << (static_cast<double>(sustained->frame_count) / kSr) << " s)\n";

        offroad::audio::SampledDieselEngine engine(&*idleMain, &*accel, {}, &*sustained);
        offroad::audio::AudioTelemetry t{};
        t.engine_rpm = 1600.0f;
        t.throttle = 0.6f;
        t.acoustic_load = 0.7f;
        engine.setTelemetry(t);

        std::vector<float> out(kSr * 2 / 4, 0.0f);
        engine.process(out.data(), out.size() / 2, kSr);
        check(computeRms(out) > 0.005f, "real WAV clips produce audible finite RMS");
    }
}

} // namespace

int main(int argc, char** argv) {
    testIdleLoopBoundaryAndCrossfade();
    testAccelLayerEnvelopeAndEndFade();
    testSustainedLoadProlongedThrottleAndGearShifts();
    testPauseInvalidTelemetryDeterminismAndSampleRates();
    if (argc > 1) {
        testRealWavAssets(argv[1]);
    }

    if (gFailures == 0) {
        std::cout << "ALL SAMPLED DIESEL ENGINE TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " SAMPLED DIESEL ENGINE TEST(S) FAILED\n";
    return 1;
}
