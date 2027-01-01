#include "audio/QuadWalkerAudioSynth.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

float computeRms(const std::vector<float>& interleaved) {
    if (interleaved.empty()) {
        return 0.0f;
    }
    double sumSq = 0.0;
    for (float s : interleaved) {
        sumSq += static_cast<double>(s) * static_cast<double>(s);
    }
    return static_cast<float>(std::sqrt(sumSq / static_cast<double>(interleaved.size())));
}

float computePeak(const std::vector<float>& interleaved) {
    float peak = 0.0f;
    for (float s : interleaved) {
        peak = std::max(peak, std::abs(s));
    }
    return peak;
}

float computeBandPowerGoertzel(const std::vector<float>& interleaved, std::uint32_t sampleRate, float freqHz) {
    const std::size_t frames = interleaved.size() / 2;
    if (frames == 0 || sampleRate == 0) {
        return 0.0f;
    }
    const double k = 2.0 * std::cos(2.0 * 3.14159265358979323846 * freqHz / static_cast<double>(sampleRate));
    double s1 = 0.0;
    double s2 = 0.0;
    for (std::size_t i = 0; i < frames; ++i) {
        const double x = 0.5 * (static_cast<double>(interleaved[i * 2 + 0]) + static_cast<double>(interleaved[i * 2 + 1]));
        const double s0 = x + k * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    const double power = s1 * s1 + s2 * s2 - k * s1 * s2;
    return static_cast<float>(std::sqrt(std::max(0.0, power)) / static_cast<double>(frames));
}

struct BandEnergy {
    float lowMidRms = 0.0f; // 40-900 Hz
    float highRms = 0.0f;   // > 2.0 kHz
    float hfRatio() const { return highRms / std::max(1.0e-5f, lowMidRms); }
};

BandEnergy measureBandEnergy(const std::vector<float>& interleaved, std::uint32_t sampleRate) {
    const std::size_t frames = interleaved.size() / 2;
    if (frames == 0 || sampleRate == 0) {
        return {};
    }
    const float sr = static_cast<float>(sampleRate);
    constexpr float kTwoPi = 6.28318530717958647692f;
    const float lp900 = 1.0f - std::exp(-kTwoPi * 900.0f / sr);
    const float hp2000 = std::exp(-kTwoPi * 2000.0f / sr);

    float l1 = 0.0f, l2 = 0.0f;
    float hPrev1 = 0.0f, h1 = 0.0f;
    float hPrev2 = 0.0f, h2 = 0.0f;
    double sumLow = 0.0;
    double sumHigh = 0.0;
    for (std::size_t i = 0; i < frames; ++i) {
        const float x = 0.5f * (interleaved[i * 2 + 0] + interleaved[i * 2 + 1]);
        l1 += (x - l1) * lp900;
        l2 += (l1 - l2) * lp900;
        sumLow += static_cast<double>(l2) * static_cast<double>(l2);

        h1 = hp2000 * (h1 + x - hPrev1);
        hPrev1 = x;
        h2 = hp2000 * (h2 + h1 - hPrev2);
        hPrev2 = h1;
        sumHigh += static_cast<double>(h2) * static_cast<double>(h2);
    }
    BandEnergy be{};
    be.lowMidRms = static_cast<float>(std::sqrt(sumLow / static_cast<double>(frames)));
    be.highRms = static_cast<float>(std::sqrt(sumHigh / static_cast<double>(frames)));
    return be;
}

bool allFiniteAndBounded(const std::vector<float>& buf, float maxAbs) {
    for (float s : buf) {
        if (!std::isfinite(s) || std::abs(s) > maxAbs) {
            return false;
        }
    }
    return true;
}

offroad::audio::AudioTelemetry makeWalkerTelemetry(bool active = true) {
    offroad::audio::AudioTelemetry t{};
    t.valid = active;
    t.is_walker = true;
    t.engine_running = active;
    t.paused = !active;
    t.master_gain = active ? 1.0f : 0.0f;
    return t;
}

float measureIdleRms() {
    constexpr std::uint32_t kSr = 48000;
    constexpr std::size_t kFrames = 24000; // 0.5 s
    offroad::audio::QuadWalkerAudioSynth synth{};
    synth.setTelemetry(makeWalkerTelemetry(true));

    std::vector<float> warmup(9600 * 2, 0.0f);
    synth.process(warmup.data(), 9600, kSr);

    std::vector<float> buf(kFrames * 2, 0.0f);
    synth.process(buf.data(), kFrames, kSr);

    CHECK(allFiniteAndBounded(buf, 1.0f));
    const float rms = computeRms(buf);
    const float p50 = computeBandPowerGoertzel(buf, kSr, 50.0f);
    const float p100 = computeBandPowerGoertzel(buf, kSr, 100.0f);
    const float p150 = computeBandPowerGoertzel(buf, kSr, 150.0f);
    const float p200 = computeBandPowerGoertzel(buf, kSr, 200.0f);

    std::cout << "[QuadWalkerAudio Idle] rms=" << rms << " p50=" << p50
              << " p100=" << p100 << " p150=" << p150 << " p200=" << p200 << "\n";

    // Lowered idle hum (~0.013-0.017 RMS, -8 to -10 dB below prior 0.0415) with exact harmonic character.
    CHECK(rms > 0.011f && rms < 0.019f);
    CHECK(p100 > p50 * 0.9f);
    CHECK((p100 + p150 + p200) > p50 * 1.2f);
    return rms;
}

void testSurfacePresenceAndRmsRatios(float idleRms) {
    constexpr std::uint32_t kSr = 48000;
    constexpr std::size_t kWarmup = 9600;
    constexpr std::size_t kFrames = 14400; // 0.3 s

    auto renderStep = [&](offroad::audio::WalkerSurfaceType surf, float speedMps) {
        offroad::audio::QuadWalkerAudioSynth s{};
        auto tel = makeWalkerTelemetry(true);
        tel.walker.horiz_speed_mps = speedMps;
        s.setTelemetry(tel);
        std::vector<float> warm(kWarmup * 2, 0.0f);
        s.process(warm.data(), kWarmup, kSr);

        offroad::audio::WalkerFootEventTelemetry ev{};
        ev.leg_index = 0;
        ev.is_touchdown = true;
        ev.surface = surf;
        ev.impact_speed_mps = 2.0f;
        ev.spring_force_n = 11000.0f;
        s.triggerFootEvent(ev);

        std::vector<float> b(kFrames * 2, 0.0f);
        s.process(b.data(), kFrames, kSr);
        CHECK(allFiniteAndBounded(b, 1.0f));
        return b;
    };

    const auto firm = renderStep(offroad::audio::WalkerSurfaceType::FirmGround, 3.9f);
    const auto snow = renderStep(offroad::audio::WalkerSurfaceType::Snow, 3.9f);
    const auto water = renderStep(offroad::audio::WalkerSurfaceType::Water, 3.9f);

    const auto firmBE = measureBandEnergy(firm, kSr);
    const auto snowBE = measureBandEnergy(snow, kSr);
    const auto waterBE = measureBandEnergy(water, kSr);
    const float firmRms = computeRms(firm);
    const float snowRms = computeRms(snow);
    const float waterRms = computeRms(water);
    const float firmPeak = computePeak(firm);
    const float snowPeak = computePeak(snow);
    const float waterPeak = computePeak(water);

    std::cout << "[QuadWalkerAudio Firm ] rms=" << firmRms << " vsIdle=" << (firmRms / idleRms)
              << " peak=" << firmPeak << " lowMid=" << firmBE.lowMidRms
              << " hi2k=" << firmBE.highRms << " hfRatio=" << firmBE.hfRatio() << "\n";
    std::cout << "[QuadWalkerAudio Snow ] rms=" << snowRms << " vsIdle=" << (snowRms / idleRms)
              << " peak=" << snowPeak << " lowMid=" << snowBE.lowMidRms
              << " hi2k=" << snowBE.highRms << " hfRatio=" << snowBE.hfRatio() << "\n";
    std::cout << "[QuadWalkerAudio Water] rms=" << waterRms << " vsIdle=" << (waterRms / idleRms)
              << " peak=" << waterPeak << " lowMid=" << waterBE.lowMidRms
              << " hi2k=" << waterBE.highRms << " hfRatio=" << waterBE.hfRatio() << "\n";

    // Footsteps must sit unmistakably above the lowered idle hum in perceived RMS
    CHECK(firmRms > idleRms * 5.0f);
    CHECK(snowRms > idleRms * 3.0f);
    CHECK(waterRms > idleRms * 3.5f);

    // Anti-cymbal / anti-TV-static gates (>2 kHz stays strictly restrained)
    CHECK(firmBE.hfRatio() < 0.15f);
    CHECK(snowBE.hfRatio() < 0.12f);
    CHECK(waterBE.hfRatio() < 0.12f);

    // Snow remains softer and darker than firm ground
    CHECK(snowPeak < firmPeak * 0.88f);
    CHECK(snowBE.highRms <= firmBE.highRms + 1.0e-3f);

    // Water splash peak stays below firm stomp peak
    CHECK(waterPeak < firmPeak * 0.95f);
    CHECK(waterBE.lowMidRms > 0.05f);
}

void testCrouchPresenceAndRmsRatio(float idleRms) {
    constexpr std::uint32_t kSr = 48000;
    constexpr std::size_t kWarmup = 9600;
    constexpr std::size_t kFrames = 19200; // 0.4 s

    offroad::audio::QuadWalkerAudioSynth synth{};
    auto tel = makeWalkerTelemetry(true);
    tel.walker.crouch_amount = 0.45f;
    tel.walker.crouch_velocity = 0.95f;
    synth.setTelemetry(tel);

    std::vector<float> warm(kWarmup * 2, 0.0f);
    synth.process(warm.data(), kWarmup, kSr);

    std::vector<float> buf(kFrames * 2, 0.0f);
    synth.process(buf.data(), kFrames, kSr);

    CHECK(allFiniteAndBounded(buf, 1.0f));
    const auto be = measureBandEnergy(buf, kSr);
    const float rms = computeRms(buf);
    float maxSingleTone = 0.0f;
    for (float f = 260.0f; f <= 700.0f; f += 20.0f) {
        maxSingleTone = std::max(maxSingleTone, computeBandPowerGoertzel(buf, kSr, f));
    }
    const float tonalityRatio = maxSingleTone / std::max(1.0e-5f, rms);

    std::cout << "[QuadWalkerAudio Crouch] rms=" << rms << " vsIdle=" << (rms / idleRms)
              << " lowMid=" << be.lowMidRms << " hi2k=" << be.highRms
              << " hfRatio=" << be.hfRatio() << " tonality=" << tonalityRatio << "\n";

    // Restored crouch must stand clearly above idle hum and remain broadband (no slide whistle)
    CHECK(rms > idleRms * 4.5f);
    CHECK(tonalityRatio < 0.15f);
}

void testRapidTrotHeadroom14Kmh() {
    constexpr std::uint32_t kSr = 48000;
    constexpr std::size_t kChunk = 2400; // 50 ms
    offroad::audio::QuadWalkerAudioSynth synth{};
    auto tel = makeWalkerTelemetry(true);
    tel.walker.horiz_speed_mps = 3.9f; // ~14 km/h
    tel.walker.drive_input = 1.0f;
    synth.setTelemetry(tel);

    std::vector<float> warm(9600 * 2, 0.0f);
    synth.process(warm.data(), 9600, kSr);

    float maxPeak = 0.0f;
    std::vector<float> chunk(kChunk * 2, 0.0f);
    for (int step = 0; step < 20; ++step) {
        const std::uint8_t leg = static_cast<std::uint8_t>(step % 4);
        tel.walker.legs[leg].swinging = true;
        tel.walker.legs[(leg + 1) % 4].swinging = false;
        synth.setTelemetry(tel);

        offroad::audio::WalkerFootEventTelemetry ev{};
        ev.leg_index = leg;
        ev.is_touchdown = (step % 2 == 0);
        ev.is_liftoff = (step % 2 == 1);
        ev.surface = (step < 10)
            ? offroad::audio::WalkerSurfaceType::FirmGround
            : offroad::audio::WalkerSurfaceType::Water;
        ev.impact_speed_mps = 2.6f;
        ev.spring_force_n = 14000.0f;
        synth.triggerFootEvent(ev);

        synth.process(chunk.data(), kChunk, kSr);
        CHECK(allFiniteAndBounded(chunk, 0.85f));
        maxPeak = std::max(maxPeak, computePeak(chunk));
    }
    std::cout << "[QuadWalkerAudio Trot14] maxPeak=" << maxPeak << "\n";
    CHECK(maxPeak > 0.30f && maxPeak < 0.85f);
}

void testSilenceAndSwitchingSafety() {
    constexpr std::uint32_t kSr = 48000;
    offroad::audio::QuadWalkerAudioSynth synth{};
    synth.setTelemetry(makeWalkerTelemetry(true));

    std::vector<float> buf(9600 * 2, 0.0f);
    synth.process(buf.data(), 9600, kSr);
    CHECK(computeRms(buf) > 0.008f);

    auto offTel = makeWalkerTelemetry(false);
    offTel.is_walker = false;
    synth.setTelemetry(offTel);

    std::vector<float> fadeBuf(12000 * 2, 0.0f);
    synth.process(fadeBuf.data(), 12000, kSr);
    CHECK(allFiniteAndBounded(fadeBuf, 1.0f));

    std::vector<float> silentBuf(4096 * 2, 0.0f);
    synth.process(silentBuf.data(), 4096, kSr);
    CHECK(computePeak(silentBuf) == 0.0f);
    CHECK(synth.smoothedGain() == 0.0f);
}

} // namespace

int main() {
    const float idleRms = measureIdleRms();
    testSurfacePresenceAndRmsRatios(idleRms);
    testCrouchPresenceAndRmsRatio(idleRms);
    testRapidTrotHeadroom14Kmh();
    testSilenceAndSwitchingSafety();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All QuadWalkerAudio tests passed.\n";
    return 0;
}
