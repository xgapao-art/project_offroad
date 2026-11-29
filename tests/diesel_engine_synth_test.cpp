#include "audio/DieselEngineSynth.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++gFailures;
    }
}

float computeRms(const std::vector<float>& stereo) {
    double sumSq = 0.0;
    for (std::size_t i = 0; i < stereo.size(); i += 2) {
        const double s = static_cast<double>(stereo[i]);
        sumSq += s * s;
    }
    return static_cast<float>(std::sqrt(sumSq / static_cast<double>(stereo.size() / 2)));
}

std::size_t countPositiveZeroCrossings(const std::vector<float>& stereo) {
    std::size_t count = 0;
    for (std::size_t i = 2; i < stereo.size(); i += 2) {
        if (stereo[i - 2] <= 0.0f && stereo[i] > 0.0f) {
            ++count;
        }
    }
    return count;
}

void testFiringFrequencyMappingAndCylinders() {
    using offroad::audio::DieselEngineSynth;

    check(std::abs(DieselEngineSynth::computeFiringFrequencyHz(4, 900.0f) - 30.0f) < 1e-4f,
          "4 cyl @ 900 RPM = 30 Hz");
    check(std::abs(DieselEngineSynth::computeFiringFrequencyHz(4, 3400.0f) - (3400.0f / 30.0f)) < 1e-3f,
          "4 cyl @ 3400 RPM ~= 113.33 Hz");
    check(std::abs(DieselEngineSynth::computeFiringFrequencyHz(4, 4500.0f) - 150.0f) < 1e-4f,
          "4 cyl @ 4500 RPM = 150 Hz");
    check(std::abs(DieselEngineSynth::computeFiringFrequencyHz(6, 1200.0f) - 60.0f) < 1e-4f,
          "configurable 6 cyl @ 1200 RPM = 60 Hz");
    check(std::abs(DieselEngineSynth::computeFiringFrequencyHz(5, 1200.0f) - 50.0f) < 1e-4f,
          "configurable 5 cyl @ 1200 RPM = 50 Hz");
}

void testDeterminism() {
    auto renderSequence = [](std::uint32_t sampleRate) {
        offroad::audio::DieselEngineSynth synth;
        offroad::audio::AudioTelemetry telem{};
        telem.engine_rpm = 1800.0f;
        telem.throttle = 0.4f;
        telem.acoustic_load = 0.5f;
        synth.setTelemetry(telem);
        std::vector<float> buf(sampleRate * 2 / 4, 0.0f);
        synth.process(buf.data(), buf.size() / 2, sampleRate);
        return buf;
    };

    const auto a = renderSequence(48000);
    const auto b = renderSequence(48000);
    check(a == b, "identical inputs and initial state produce bit-identical output");
}

void testPhaseContinuityAndSmoothTransitions() {
    offroad::audio::DieselEngineSynth synth;
    offroad::audio::AudioTelemetry telem{};
    telem.engine_rpm = 900.0f;
    telem.master_gain = 1.0f;
    synth.setTelemetry(telem);

    constexpr std::uint32_t kSr = 48000;
    std::vector<float> buf1(kSr * 2 / 2, 0.0f);
    synth.process(buf1.data(), buf1.size() / 2, kSr);
    const double phaseBeforeJump = synth.phase();
    const float lastSampleBefore = buf1[buf1.size() - 2];

    // Abrupt RPM and throttle jump must not reset phase or create a large step click
    telem.engine_rpm = 3400.0f;
    telem.throttle = 1.0f;
    telem.acoustic_load = 0.9f;
    synth.setTelemetry(telem);

    std::vector<float> buf2(kSr * 2 / 2, 0.0f);
    synth.process(buf2.data(), buf2.size() / 2, kSr);
    const float firstSampleAfter = buf2[0];

    check(std::abs(firstSampleAfter - lastSampleBefore) < 0.25f,
          "no click discontinuity across abrupt RPM/throttle change");
    check(phaseBeforeJump >= 0.0 && phaseBeforeJump < 1.0, "phase remains normalized");

    const std::size_t zcIdle = countPositiveZeroCrossings(buf1);
    const std::size_t zcHigh = countPositiveZeroCrossings(buf2);
    check(zcHigh > zcIdle, "higher RPM increases zero-crossing / firing event rate");
}

void testPauseAndInvalidTelemetrySilence() {
    constexpr std::uint32_t kSr = 44100;
    offroad::audio::DieselEngineSynth synth;
    offroad::audio::AudioTelemetry telem{};
    telem.engine_rpm = 1200.0f;
    telem.master_gain = 1.0f;
    synth.setTelemetry(telem);

    std::vector<float> buf(kSr * 2 / 4, 0.0f);
    synth.process(buf.data(), buf.size() / 2, kSr);
    check(computeRms(buf) > 0.02f, "idle running at zero speed produces audible output");

    // Pause -> smooth fade to silence
    telem.paused = true;
    synth.setTelemetry(telem);
    std::vector<float> fadeBuf(kSr * 2 / 2, 0.0f);
    synth.process(fadeBuf.data(), fadeBuf.size() / 2, kSr);
    std::vector<float> tailBuf(kSr * 2 / 10, 0.0f);
    synth.process(tailBuf.data(), tailBuf.size() / 2, kSr);
    check(computeRms(tailBuf) < 1e-4f, "paused state fades smoothly to silence");

    // Invalid / NaN / Inf / negative RPM / bad gain
    offroad::audio::AudioTelemetry bad{};
    bad.engine_rpm = std::nanf("");
    bad.throttle = std::numeric_limits<float>::infinity();
    bad.acoustic_load = -5.0f;
    bad.master_gain = std::nanf("");
    bad.valid = false;
    synth.setTelemetry(bad);

    std::vector<float> safeBuf(kSr * 2 / 10, 0.0f);
    synth.process(safeBuf.data(), safeBuf.size() / 2, kSr);
    const float maxAmp = synth.config().max_output_amplitude;
    bool allFiniteBounded = true;
    for (float s : safeBuf) {
        if (!std::isfinite(s) || std::abs(s) > maxAmp) {
            allFiniteBounded = false;
            break;
        }
    }
    check(allFiniteBounded, "NaN/Inf/invalid telemetry stays finite and within safety range");
}

void testSampleRates44100And48000() {
    for (std::uint32_t sr : {44100u, 48000u}) {
        offroad::audio::DieselEngineSynth synth;
        offroad::audio::AudioTelemetry telem{};
        telem.engine_rpm = 2200.0f;
        telem.throttle = 0.6f;
        telem.acoustic_load = 0.7f;
        synth.setTelemetry(telem);

        std::vector<float> buf(sr * 2 / 4, 0.0f);
        synth.process(buf.data(), buf.size() / 2, sr);
        const float rms = computeRms(buf);
        check(rms > 0.02f && rms < 0.95f, "valid finite RMS at 44100 and 48000 Hz");
    }
}

} // namespace

int main() {
    testFiringFrequencyMappingAndCylinders();
    testDeterminism();
    testPhaseContinuityAndSmoothTransitions();
    testPauseAndInvalidTelemetrySilence();
    testSampleRates44100And48000();

    if (gFailures == 0) {
        std::cout << "ALL DIESEL ENGINE SYNTH TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " DIESEL ENGINE SYNTH TEST(S) FAILED\n";
    return 1;
}
